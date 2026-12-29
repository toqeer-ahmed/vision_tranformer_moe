"""Finish the pinned WHU download using the existing HF login, then resume offline.

Does not alter the frozen experiment package, policy, settings, caches or data.
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from resume_failure_aware import original_worktree,read,run_with_log,marker_counts
# Set before importing huggingface_hub. Use its supported HTTP transfer path.
os.environ["HF_HUB_DISABLE_XET"]="1"

def retry_delay(response,attempt):
    # Honor service-provided delay, or use a conservative fallback.
    value=(getattr(response,"headers",{}) or {}).get("Retry-After","")
    try:seconds=float(value)
    except (TypeError,ValueError):
        try:seconds=(parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds()
        except (TypeError,ValueError,OverflowError):seconds=0
    return max(300*attempt,int(seconds)+5)

def download_with_backoff(download,kwargs,attempts=3,sleep=time.sleep):
    for attempt in range(1,attempts+1):
        try:return download(**kwargs)
        except Exception as exc:
            response=getattr(exc,"response",None)
            if getattr(response,"status_code",None)!=429 or attempt==attempts:
                raise
            delay=retry_delay(response,attempt)
            print(f"Hub rate limit: waiting {delay}s before retry {attempt+1}/{attempts}.",flush=True)
            sleep(delay)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    a=p.parse_args()
    repo=a.repo.expanduser().resolve();base=a.base.expanduser().resolve()
    origin=base/"failure_aware_v1";out=base/"failure_aware_v1_parserfix"
    root=out/"full";plan=read(root/"plan.json")
    smoke=read(out/"smoke/manifest.json")
    if (plan["study"]!="failure-aware-v1" or not plan.get("cache_migration")
        or smoke.get("status")!="smoke_passed" or smoke.get("plan")!=plan):
        raise RuntimeError("Expected the existing corrected run and matching smoke manifest.")
    if not (root/"policy_seal.json").is_file():raise RuntimeError("Development policy was not locked.")
    zip_path=root/"RETURN_failure_aware_full.zip"
    if zip_path.is_file():
        print("Already completed:",zip_path,flush=True);return
    cwd=original_worktree(repo,base,plan["commit"])
    sys.path.insert(0,str(cwd))
    from failure_aware_research.provenance import resolve_archive,digest
    from failure_aware_research.datasets import REPO_ID,REVISION,paired
    policy=read(root/"policy_seal.json")
    if digest(root/"return/locked_two_stage_policy.json")!=policy["policy_sha256"]:
        raise RuntimeError("Existing locked policy checksum mismatch. Stop.")
    if REVISION!=plan["whu_revision"]:raise RuntimeError("Wrong frozen WHU release.")
    from huggingface_hub import get_token,snapshot_download
    if not get_token():
        raise RuntimeError("No saved HF read token. In your activated terminal run hf auth login, then rerun.")
    dest=base/"public_archives"/("busi_whu_"+REVISION[:12])
    print("Frozen commit:",plan["commit"],"policy SHA:",policy["policy_sha256"],flush=True)
    print("Continuing exact author snapshot in",dest,"using saved HF login; one download worker.",flush=True)
    snap=Path(download_with_backoff(snapshot_download,dict(repo_id=REPO_ID,repo_type="dataset",revision=REVISION,
         allow_patterns=["*/images/*","*/masks/*","*/metadata.csv","README.md"],
         local_dir=str(dest),token=True,local_files_only=False,max_workers=1)))
    # No independent mask pixel outcomes are inspected. The original adapter
    # still validates image geometry, mask values and records content digests.
    if snap.resolve()!=dest.resolve() or len(paired(snap))!=927:
        raise RuntimeError("Pinned snapshot does not contain all 927 exact image/mask pairs.")
    print("WHU download completed; all 927 pairs verified by filename.",flush=True)
    prior=base/"reliability_v1/full";roots=(base,Path.home()/"Downloads",repo)
    archives={
        "selective-archive":resolve_archive(base/"selective_refinement_v1/full/RETURN_selective_refinement_full.zip",roots,plan["archives"]["selective"]),
        "reliability-archive":resolve_archive(prior/"RETURN_reliability_full.zip",roots,plan["archives"]["reliability"])}
    if plan["multidomain_evidence"]["mode"]=="original_archive_and_all_payloads_verified":
        archives["multidomain-archive"]=resolve_archive(base/"multidomain_v1/full/RETURN_multidomain_full.zip",roots,plan["archives"]["multidomain"])
    optional=base/"independent_normal_manifest.json"
    expected=plan.get("authorized_manifest_sha256")
    if expected and (not optional.is_file() or digest(optional)!=expected):raise RuntimeError("Original optional cohort manifest changed.")
    py=repo/".venv/bin/python"
    cmd=[str(py),"-u","-X","faulthandler","-m","failure_aware_research.run"]
    for n,v in archives.items():cmd.extend(["--"+n,str(v)])
    cmd.extend(["--prior",str(prior),"--cache",str(base/"public_archives"),"--weights",str(base/"weights"),
      "--output",str(out),"--resume-parser-fix-from",str(origin),
      "--batch-size",str(plan["batch"]),"--epochs",str(plan["epochs"]),"--stage","full"])
    if expected:cmd.extend(["--authorized-manifest",str(optional)])
    # Omit --download: all prior inputs and complete WHU snapshot are local.
    # The frozen runner independently checks plan/runtime/policy and all caches.
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",CUBLAS_WORKSPACE_CONFIG=":4096:8",
             PYTHONUNBUFFERED="1",PYTHONFAULTHANDLER="1",NO_ALBUMENTATIONS_UPDATE="1",HF_HUB_OFFLINE="1")
    print("Offline resume; completed markers:",marker_counts(out),flush=True)
    rc=run_with_log(cmd,cwd,env,out/"full.log")
    if rc!=0 or not zip_path.is_file():raise RuntimeError(f"Resume stopped ({rc}); check {out/'full.log'}.")
    print("Completed:",zip_path,flush=True)

if __name__=="__main__":main()
