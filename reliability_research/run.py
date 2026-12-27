"""Remote GPU study: source-only presence calibration, CNN anchor, reverse transfer."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import argparse
import fcntl
import gc
import hashlib
import json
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
import yaml
from PIL import Image
from torchvision.models import ResNet18_Weights
from protocol_v2.provenance import git_info, environment_info
from sam_research import remote_gpu as old
from sam_research.evaluation import image_record
from confidence_research.run import resnet_init, alias, require
from confidence_research.worker import digest, dump, csv_out, SAM3_SOURCE
from .data import reverse_split
from .policy import fit_temperature, fit_gates, presence_prob, base_masks, methods
from .training import train_model, load_trained, segment_predictions, presence_logits
from .summary import analyze

REPO = Path(__file__).resolve().parents[1]
GENERATORS = ("swin_vanilla", "resnet50_unet", "deeplabv3")
FOUNDATIONS = ("sam_vit_h", "sam2.1_hiera_large", "medsam_vit_b", "sam3", "boxfill_box", "boxfill_ellipse")
EXPECTED = {"busi": (780,647), "busbra": (1875,1875), "breast": (256,252), "bus_uclm": (670,260)}


def code_hash():
    # Hash each actual source file used, even if the user edits the notebook.
    files = []
    for name in ("protocol_v2", "confidence_research", "reliability_research", "sam_research", "models", "evaluation"):
        files.extend(p for p in (REPO/name).rglob("*.py") if "__pycache__" not in p.parts)
    files += list((REPO/"sam_research/configs").rglob("*.yaml"))
    files += [REPO/"sam_research/configs/busi_screened_folds.json"]
    return hashlib.sha256("".join(str(f.relative_to(REPO))+":"+digest(f)+"\n" for f in sorted(files)).encode()).hexdigest()


def presence_init(weights, online):
    url = ResNet18_Weights.IMAGENET1K_V1.url
    dest = weights/url.split("/")[-1]
    if not dest.is_file():
        require(online,"Missing cached ResNet18 initialization; enable downloads")
        torch.hub.load_state_dict_from_url(url,model_dir=str(weights),check_hash=True,map_location="cpu")
    require(digest(dest).startswith(dest.stem.split("-")[-1]),"ResNet18 initialization hash mismatch")
    return dest


def parts_for(fold, samples):
    index = {s.sample_id:s for s in samples}
    return {role:[index[k] for k in fold[role]] for role in ("train","val","test")}


def evaluation_samples(samples, parts, source, direction, smoke):
    names = list(samples) if direction == "forward" else ["busbra", "busi"]
    out = {d:parts["test"] if d==source else samples[d] for d in names}
    if smoke:
        # Debug data are never used for paper scores. Include normal BUSI examples.
        out = {d: (v[:3]+v[-3:] if len(v)>6 else v) for d,v in out.items()}
    return out


def prediction_task(root, folder, meta, gen, init, direction, seed, fold, parts, evaluation, cases, groups,
                    logits, salt, flagged, batch, hd95):
    target = root/"predictions"/direction/gen/f"fold{fold}_seed{seed}"
    target.mkdir(parents=True, exist_ok=True)
    marker = target/"complete.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        require(saved["checkpoint"]==meta["files"]["best.pt"],"Prediction checkpoint changed")
        require(all(digest(target/n)==s for n,s in saved["files"].items()),"Prediction cache damaged")
        return target,saved
    model = load_trained(gen,init,folder)
    validation = []
    for key,gt,raw,conf in segment_predictions(model,parts["val"],batch):
        row=dict(role="validation",image=alias(salt,"busi" if direction=="forward" else "busbra","image",key),
                 confidence=conf,**image_record(raw,gt,False))
        if direction=="forward":
            row["presence_logit"] = logits["validation"][key]
        validation.append(row)
    if direction=="forward":
        temperature,temp_grid=fit_temperature(validation)
        old_t,old_grid,new_t,new_grid=fit_gates(validation,temperature)
        for r in validation:
            r["presence_prob"]=float(presence_prob(r["presence_logit"],temperature))
        dump(target/"calibration.json",dict(temperature=temperature,temperature_grid=temp_grid,
                                            heuristic_threshold=old_t,heuristic_grid=old_grid,
                                            presence_threshold=new_t,presence_grid=new_grid))
    else:
        temperature=old_t=new_t=None
        dump(target/"calibration.json",dict(reason="BUS-BRA source is lesion-only; no presence classifier or gate"))
    csv_out(target/"validation.csv",validation)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    files={}
    for ds, subset in evaluation.items():
        maskdir=target/ds; maskdir.mkdir(exist_ok=True)
        entries=[]; records=[]
        for key,gt,raw,conf in segment_predictions(model,subset,batch):
            ident=alias(salt,ds,"image",key)
            path=maskdir/(ident+".png")
            Image.fromarray(raw.astype(np.uint8)*255).save(path)
            files[str(path.relative_to(target))]=digest(path)
            case=cases[ds][key]
            # BUSI has no confirmed patients. Use screened duplicate groups for grouping only.
            cl=groups.get(ds,{}).get(key,case)
            z=logits[ds][key] if direction=="forward" else None
            p=float(presence_prob(z,temperature)) if z is not None else None
            e=dict(direction=direction,generator=gen,seed=seed,fold=fold,dataset=ds,image=ident,
                   case=alias(salt,ds,"case",case),cluster=alias(salt,ds,"cluster",cl),
                   overlap_flagged_case=int(case in flagged.get(ds,set())),
                   confidence=conf,presence_logit=z,presence_prob=p,temperature=temperature,
                   heuristic_threshold=old_t,presence_threshold=new_t)
            for method,mask in base_masks(raw,e).items():
                records.append(dict(**e,foundation="none",method=method,**image_record(mask,gt,hd95)))
            entries.append(dict(**e,raw_path=str(path)))
        csv_out(target/(ds+".csv"),records)
        dump(target/(ds+"_entries.json"),entries)
        for n in (ds+".csv",ds+"_entries.json"):
            files[n]=digest(target/n)
    for n in ("calibration.json","validation.csv"):
        files[n]=digest(target/n)
    torch.cuda.synchronize()
    saved=dict(checkpoint=meta["files"]["best.pt"],files=files,seconds=time.perf_counter()-start,
               peak_mib=torch.cuda.max_memory_allocated()/2**20)
    dump(marker,saved)
    del model
    gc.collect();torch.cuda.empty_cache()
    return target,saved


def export_zip(root, export, mode, status):
    dump(export/"checksums.json",{p.name:digest(p) for p in sorted(export.iterdir()) if p.name!="checksums.json"})
    archive=root/("RETURN_reliability_"+mode+("_partial" if status!="complete" else "")+".zip")
    tmp=archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(export.iterdir()):
            z.write(p,p.name)
    tmp.replace(archive)
    return archive


def main():
    p=argparse.ArgumentParser()
    for x in ("cache","weights","output"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--mode",choices=("full","smoke"),required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,123,2026])
    p.add_argument("--directions",nargs="+",choices=("forward","reverse"),default=["forward","reverse"])
    p.add_argument("--generators",nargs="+",choices=GENERATORS,default=list(GENERATORS))
    p.add_argument("--foundations",nargs="+",choices=FOUNDATIONS,default=["sam_vit_h","sam2.1_hiera_large"])
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--presence-epochs",type=int,default=25)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--download",action="store_true")
    p.add_argument("--hd95",action="store_true")
    p.add_argument("--allow-nonidentical-smoke",action="store_true")
    p.add_argument("--sam3-python",type=Path)
    p.add_argument("--sam3-checkpoint",type=Path)
    a=p.parse_args()
    require(torch.cuda.is_available(),"Use the CUDA kernel")
    require(os.environ["CUBLAS_WORKSPACE_CONFIG"] in (":4096:8",":16:8"),"Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before Python starts")
    require(a.batch_size>=2 and a.epochs>0 and a.presence_epochs>0,"Invalid training budget")
    require(all(len(set(z))==len(z) for z in (a.seeds,a.directions,a.generators,a.foundations)) and
            all(x>=0 for x in a.seeds),"Duplicate/invalid experiment setting")
    smoke=a.mode=="smoke"
    seeds=[a.seeds[0]] if smoke else a.seeds
    root=a.output.expanduser().resolve()/a.mode
    require(not root.is_relative_to(REPO),"Store private evidence outside Git")
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    lock=(root/".lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.cache=a.cache.expanduser().resolve(); a.weights=a.weights.expanduser().resolve()
    a.cache.mkdir(parents=True,exist_ok=True);a.weights.mkdir(parents=True,exist_ok=True)
    status=git_info()
    require(status["commit"] is not None,"Run inside a Git checkout")
    # Notebook settings can be edited; executable/source modifications are not silently hidden.
    if status["dirty"]:
        print("Dirty checkout recorded. Source content hashes will be frozen. Exploratory only.",flush=True)
    settings=dict(code_sha256=code_hash(),environment=environment_info(),packages=old.versions(),
                  generators=a.generators,foundations=a.foundations,directions=a.directions,
                  batch=a.batch_size,epochs=a.epochs,presence_epochs=a.presence_epochs,hd95=a.hd95,
                  cudnn_benchmark=False,cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],first_seed=seeds[0])
    # environment_info includes the runtime cudnn flag; make this consistent before freeze.
    torch.backends.cudnn.deterministic=True
    settings["environment"]=environment_info()
    if not smoke:
        smoke_manifest=a.output.expanduser().resolve()/"smoke/return/manifest.json"
        require(smoke_manifest.exists(),"Run MODE='smoke' first")
        sm=json.loads(smoke_manifest.read_text())
        require(sm["status"]=="complete" and sm["settings"]==settings,"Smoke settings differ or incomplete; rerun smoke in a new OUTPUT")
        require(sm["repeat_identical"] or a.allow_nonidentical_smoke,
                "Repeated smoke weights differ. Investigate; only explicit override allows exploratory full run.")
    with tempfile.TemporaryDirectory(dir=root) as work:
        dirs,samples,cases,foldmap,fingerprint,split_path,cohorts=old.public_inputs(a.cache,Path(work),root,False,False,a.download)
        split=json.loads(split_path.read_text())
        groups={"busi":{s["id"]:s["group"] for s in split["samples"]}}
        folds={"forward":split["folds"]}
        reverse=None
        if "reverse" in a.directions:
            reverse=reverse_split(samples["busbra"],cases["busbra"])
            folds["reverse"]=reverse["folds"]
            # On the reverse source, groups merge patients that the image screen links.
            groups["busbra"]=reverse["groups"]
            dump(root/"private_reverse_split.json",reverse)
        flagged={}
        for ds,src,key in json.loads((root/"private_overlap_candidates.json").read_text()):
            if key in cases[ds]:
                flagged.setdefault(ds,set()).add(cases[ds][key])
                flagged.setdefault("busi",set()).add(cases["busi"][src])
        init={}
        if "swin_vanilla" in a.generators:
            init["swin_vanilla"]=old.swin_init(a.weights,a.download)
        if any(g in a.generators for g in ("resnet50_unet","deeplabv3")):
            r=resnet_init(a.weights,a.download)
            init.update({g:r for g in a.generators if g!="swin_vanilla"})
        if "forward" in a.directions:
            init["presence"]=presence_init(a.weights,a.download)
        model_cfgs={};weights={}
        for m in a.foundations:
            if m=="sam3":
                require(a.sam3_python is not None and a.sam3_python.is_file(),"Specify existing SAM3 Python 3.12 environment")
                cfg=yaml.safe_load((REPO/"sam_research/configs/models/sam3.yaml").read_text())
                if a.sam3_checkpoint is not None:
                    cfg["checkpoint"]=str(a.sam3_checkpoint.expanduser().resolve())
                    require(Path(cfg["checkpoint"]).is_file(),"Explicit SAM3 checkpoint missing")
                    weights[m]=digest(Path(cfg["checkpoint"]))
                model_cfgs[m]=cfg
            else:
                model_cfgs[m],weights[m]=old.config_for(m,a.weights,a.download)
        plan=dict(settings=settings,mode=a.mode,seeds=seeds,commit=status["commit"],
                  source_split_sha256=digest(split_path),
                  reverse_split_sha256=digest(root/"private_reverse_split.json") if reverse else None,
                  reverse_screen={k:v for k,v in reverse.items() if k not in ("folds","groups")} if reverse else None,
                  cohort_provenance=cohorts,dataset_fingerprint=fingerprint,
                  initial_weights={n:(digest(v) if v.is_file() else old.files_digest(sorted(p for p in v.iterdir() if p.is_file()))) for n,v in init.items()},
                  foundation_weights=weights,allow_nonidentical_smoke=a.allow_nonidentical_smoke,
                  interpretation="Exploratory; no untouched external confirmation. Same inner validation for checkpoint and calibration.")
        planfile=root/"plan.json"
        if planfile.exists():
            require(json.loads(planfile.read_text())==plan,"Frozen experiment plan changed. Use a new OUTPUT root.")
        else:
            require(not (root/"training").exists(),"Existing untracked training results")
            dump(planfile,plan)
        if not smoke:
            require(sm["initial_weights"]==plan["initial_weights"] and sm["foundation_weights"]==plan["foundation_weights"] and
                    sm["source_split_sha256"]==plan["source_split_sha256"] and sm["reverse_split_sha256"]==plan["reverse_split_sha256"] and
                    sm["dataset_fingerprint"]==plan["dataset_fingerprint"] and sm["cohort_provenance"]==plan["cohort_provenance"],
                    "Data, split or weights changed since smoke")
        saltfile=root/"private_alias_key.txt"
        if not saltfile.exists():
            saltfile.write_text(secrets.token_hex(32));saltfile.chmod(0o600)
        salt=saltfile.read_text()
        tasks={ds:{} for ds in samples}
        info=[];hist=[];val=[];cal=[];pairs=[];base_paths=[];repeat=[]
        for direction in a.directions:
            source="busi" if direction=="forward" else "busbra"
            for seed in seeds:
                for fold in folds[direction][:1 if smoke else 5]:
                    k=fold["fold"]
                    parts=parts_for(fold,samples[source])
                    evaluation=evaluation_samples(samples,parts,source,direction,smoke)
                    z={}
                    names=(["presence"] if direction=="forward" else [])+a.generators
                    for name in names:
                        folder=root/"training"/direction/name/f"fold{k}_seed{seed}"
                        epochs=a.presence_epochs if name=="presence" else a.epochs
                        patience=5 if name=="presence" else 10
                        meta=train_model(folder,name,init[name],parts,seed,epochs,patience,a.batch_size,smoke)
                        labels=dict(direction=direction,generator=name,seed=seed,fold=k)
                        info.append({**labels,**meta})
                        hist.append(pd.read_csv(folder/"history.csv").assign(**labels))
                        if smoke:
                            m2=train_model(root/"repeat"/direction/name/f"fold{k}_seed{seed}",name,init[name],parts,seed,epochs,patience,a.batch_size,True)
                            repeat.append(dict(**labels,tensor_equal=meta["tensor_sha256"]==m2["tensor_sha256"],
                                               scores_equal=digest(folder/"history.csv")==m2["files"]["history.csv"],
                                               warnings=meta["deterministic_warnings"]+m2["deterministic_warnings"]))
                        if name=="presence":
                            classifier=load_trained(name,init[name],folder)
                            z["validation"]=presence_logits(classifier,parts["val"],a.batch_size)
                            for ds,subset in evaluation.items():
                                z[ds]=presence_logits(classifier,subset,a.batch_size)
                            del classifier
                            gc.collect();torch.cuda.empty_cache()
                            continue
                        target,ident=prediction_task(root,folder,meta,name,init[name],direction,seed,k,parts,
                                                   evaluation,cases,groups,z,salt,flagged,a.batch_size,a.hd95)
                        pairs.append({**labels,**ident})
                        val.append(pd.read_csv(target/"validation.csv").assign(**labels))
                        cal.append({**labels,**json.loads((target/"calibration.json").read_text())})
                        for ds,subset in evaluation.items():
                            base_paths.append((direction,ds,target/(ds+".csv")))
                            index={alias(salt,ds,"image",s.sample_id):s for s in subset}
                            for e in json.loads((target/(ds+"_entries.json")).read_text()):
                                s=index[e["image"]]
                                job=tasks[ds].setdefault(s.sample_id,dict(image_path=s.image_path,mask_paths=s.mask_paths,entries=[]))
                                job["entries"].append(e)
        jobs={ds:list(v.values()) for ds,v in tasks.items() if v}
        signature=hashlib.sha256((digest(planfile)+json.dumps(pairs,sort_keys=True)).encode()).hexdigest()
        taskfile=root/"private_jobs.json"
        dump(taskfile,dict(signature=signature,models=model_cfgs,jobs=jobs,hd95=a.hd95))
        complete=[];missing={};profiles=[];worker_paths=[]
        for m in a.foundations:
            out=root/"foundation"/m
            python=str(a.sam3_python) if m=="sam3" else sys.executable
            cmd=[python,"-u","-m","reliability_research.refine","--task",str(taskfile),"--out",str(out),"--name",m]
            if not a.download: cmd.append("--offline")
            try:
                subprocess.run(cmd,cwd=REPO,check=True)
                tmp=[]
                for ds in jobs:
                    marker=json.loads((out/(ds+".json")).read_text())
                    path=out/(ds+".csv")
                    require(digest(path)==marker["sha256"],"Worker hash mismatch")
                    tmp.append((ds,path))
                    profiles.append(dict(model=m,dataset=ds,**marker))
                if not smoke:
                    previous_worker=sm["worker_provenance"].get(m)
                    current_worker=json.loads((out/"worker.json").read_text())
                    require(previous_worker is not None and {k:v for k,v in previous_worker.items() if k!="plan"}==
                            {k:v for k,v in current_worker.items() if k!="plan"},"Foundation worker differs from smoke")
                worker_paths.extend(tmp);complete.append(m)
            except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError,KeyError) as e:
                missing[m]=type(e).__name__+": incomplete; see private terminal logs"
                print("Incomplete foundation",m,flush=True)
        export=root/"return"
        if export.exists():
            shutil.rmtree(export)
        export.mkdir()
        analysis=analyze(export,base_paths,worker_paths,a.directions,a.generators,seeds,
                         complete,EXPECTED,smoke)
        pd.concat(hist,ignore_index=True).to_csv(export/"training_history.csv",index=False)
        pd.concat(val,ignore_index=True).to_csv(export/"validation_scores.csv",index=False)
        dump(export/"calibration.json",cal)
        dump(export/"training_provenance.json",info)
        pd.DataFrame(profiles).to_csv(export/"foundation_timing.csv",index=False)
        pd.DataFrame([{k:v for k,v in x.items() if k!="files"} for x in pairs]).to_csv(export/"generator_timing.csv",index=False)
        dump(export/"repeat_smoke.json",repeat)
        manifest=dict(**plan,dirty=status["dirty"],dirty_at_end=git_info()["dirty"],status="partial" if missing else "complete",
                      completed_foundations=complete,incomplete_foundations=missing,analysis=analysis,
                      repeat_identical=all(r["tensor_equal"] and r["scores_equal"] for r in repeat) if smoke else sm["repeat_identical"],
                      worker_provenance={m:json.loads((root/"foundation"/m/"worker.json").read_text()) for m in complete})
        dump(export/"manifest.json",manifest)
        archive=export_zip(root,export,a.mode,manifest["status"])
        print("Return ZIP:",archive,"SHA256:",digest(archive),flush=True)
        if smoke and not manifest["repeat_identical"]:
            print("Repeat smoke differed: investigate before full run.",flush=True)
        if missing:
            print("Partial: resolve missing foundation runtime then rerun same settings.",flush=True)


if __name__=="__main__":
    main()
