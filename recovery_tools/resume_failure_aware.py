"""Resume an interrupted frozen failure-aware run, without editing its source or cache.

Only retries SIGSEGV when new completion markers were written. Uses the
original pinned Git commit in a separate worktree, so the runner's plan check
doesn't see the launcher commit as a change in the experiment.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

def read(path):
    return json.loads(path.read_text())

def git(repo,*args,env=None):
    return subprocess.check_output(["git","-C",str(repo),*args],env=env,text=True).strip()

def original_worktree(repo,base,commit):
    if not re.fullmatch(r"[0-9a-f]{40}",commit):
        raise ValueError("Invalid original commit in plan.")
    # Use a detached working copy: user's active checkout stays unchanged.
    root=base/"failure_aware_resume_code"/commit[:12]
    root.parent.mkdir(parents=True,exist_ok=True)
    if not root.exists():
        git(repo,"cat-file","-e",commit+"^{commit}")
        git(repo,"worktree","add","--detach",str(root),commit,
            env=dict(os.environ,GIT_LFS_SKIP_SMUDGE="1"))
    if git(root,"rev-parse","HEAD")!=commit:
        raise RuntimeError("Resume worktree is not at the frozen commit: "+str(root))
    if git(root,"status","--porcelain","--untracked-files=no"):
        raise RuntimeError("Tracked files in the resume worktree have changed; stop, do not overwrite them.")
    return root

def marker_counts(out):
    p=out/"full"/"private"
    h=sum(1 for _ in (p/"heads").glob("*/complete.json"))
    d=sum(1 for _ in (p/"dev_candidates").glob("*/*/complete.json"))
    # Count only completed caches, not directories or partial outputs.
    total=sum(1 for x in p.rglob("complete.json") if x.is_file())
    return dict(heads=h,development_recovery=d,other=max(0,total-h-d))

def made_progress(before,after):
    return all(after[k]>=v for k,v in before.items()) and any(after[k]>v for k,v in before.items())

def retryable(rc,before,after,attempt,limit):
    return rc in (-signal.SIGSEGV,128+signal.SIGSEGV) and made_progress(before,after) and attempt<limit

def diagnostics(log):
    for cmd in (["nvidia-smi"],["free","-h"]):
        try:
            result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,timeout=15,check=False)
            text=result.stdout
        except (OSError,subprocess.TimeoutExpired) as e:text=str(e)
        with log.open("a",encoding="utf-8") as f:
            f.write("\n--- "+shlex.join(cmd)+" ---\n"+text+"\n")
        print(text,flush=True)

def run_with_log(cmd,cwd,env,log):
    print("Command:",shlex.join(cmd),flush=True)
    with log.open("a",encoding="utf-8") as f:
        f.write("\n--- Recovery launch "+datetime.now(timezone.utc).isoformat()+" ---\n"+shlex.join(cmd)+"\n")
        f.flush()
        p=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                           text=True,encoding="utf-8",errors="replace",bufsize=1)
        try:
            for line in p.stdout:
                print(line,end="",flush=True);f.write(line);f.flush()
            return p.wait()
        except KeyboardInterrupt:
            p.terminate()
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            raise

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--base",type=Path,required=True)
    ap.add_argument("--max-attempts",type=int,default=3,choices=(1,2,3))
    a=ap.parse_args()
    repo=a.repo.expanduser().resolve();base=a.base.expanduser().resolve()
    out=base/"failure_aware_v1";plan_path=out/"full"/"plan.json";smoke=out/"smoke"/"manifest.json"
    if not plan_path.is_file() or not smoke.is_file():
        raise RuntimeError("Existing interrupted full run and successful smoke are required.")
    plan=read(plan_path);sm=read(smoke)
    if plan["study"]!="failure-aware-v1" or sm.get("status")!="smoke_passed" or sm.get("plan")!=plan:
        raise RuntimeError("Original smoke/full plan mismatch. Not resuming.")
    zip_path=out/"full"/"RETURN_failure_aware_full.zip"
    if zip_path.is_file():
        print("Result already exists:",zip_path,flush=True);return
    cwd=original_worktree(repo,base,plan["commit"])
    # Import only non-GPU archive lookup from the frozen worktree, not a later checkout.
    sys.path.insert(0,str(cwd))
    from failure_aware_research.provenance import resolve_archive,MULTI_SHA,digest
    prior=base/"reliability_v1/full"
    modes=plan["multidomain_evidence"]
    want_multi=modes["mode"]=="original_archive_and_all_payloads_verified"
    preferred=base/"multidomain_v1/full/RETURN_multidomain_full.zip"
    roots=(base,Path.home()/"Downloads",repo)
    archives={
        "selective-archive": resolve_archive(base/"selective_refinement_v1/full/RETURN_selective_refinement_full.zip",roots,plan["archives"]["selective"]),
        "reliability-archive": resolve_archive(prior/"RETURN_reliability_full.zip",roots,plan["archives"]["reliability"])}
    if want_multi:archives["multidomain-archive"]=resolve_archive(preferred,roots,MULTI_SHA)
    # Use exactly the stored manifest choice, even if a new optional cohort appears.
    optional=base/"independent_normal_manifest.json"
    expected=plan.get("authorized_manifest_sha256")
    if expected and (not optional.is_file() or digest(optional)!=expected):
        raise RuntimeError("Original optional cohort manifest missing or changed.")
    if not (prior/"training/forward").is_dir():raise RuntimeError("Original checkpoints missing.")
    py=repo/".venv/bin/python"
    if not py.is_file():raise RuntimeError("Research .venv is missing.")
    cmd=[str(py),"-u","-X","faulthandler","-m","failure_aware_research.run"]
    for n,p in archives.items():cmd.extend(["--"+n,str(p)])
    cmd.extend(["--prior",str(prior),"--cache",str(base/"public_archives"),"--weights",str(base/"weights"),
                "--output",str(out),"--batch-size",str(plan["batch"]),"--epochs",str(plan["epochs"]),
                "--download","--stage","full"])
    if expected:cmd.extend(["--authorized-manifest",str(optional)])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",CUBLAS_WORKSPACE_CONFIG=":4096:8",
             PYTHONUNBUFFERED="1",PYTHONFAULTHANDLER="1",NO_ALBUMENTATIONS_UPDATE="1")
    log=out/"full.log";ledger=out/"resume_attempts.jsonl"
    for attempt in range(1,a.max_attempts+1):
        before=marker_counts(out)
        print("Frozen commit:",plan["commit"],"completed markers:",before,"attempt:",attempt,flush=True)
        rc=run_with_log(cmd,cwd,env,log)
        after=marker_counts(out)
        event=dict(utc=datetime.now(timezone.utc).isoformat(),attempt=attempt,returncode=rc,before=before,after=after,
                   frozen_commit=plan["commit"])
        with ledger.open("a",encoding="utf-8") as f:f.write(json.dumps(event,sort_keys=True)+"\n")
        print("Recovery result:",event,flush=True)
        if rc==0:
            if not zip_path.is_file():raise RuntimeError("Process exited normally but result ZIP missing.")
            print("Complete:",zip_path,flush=True);return
        if rc in (-signal.SIGSEGV,128+signal.SIGSEGV):
            diagnostics(log)
        if not retryable(rc,before,after,attempt,a.max_attempts):
            raise RuntimeError("Recovery stopped safely; no scans skipped. Send the end of "+str(log)+" and "+str(ledger)+".")
        print("Segmentation fault after saving more work. Fresh process in 30 seconds.",flush=True)
        time.sleep(30)

if __name__=="__main__":main()
