"""Locate audited input archives; use a pinned, aggregate-only prior provenance record.

Only the multi-domain archive is optional: no predictions from it are consumed.
The selective and reliability archives are still required and fully verified.
"""
import hashlib
import json
import os
from pathlib import Path

MULTI_SHA="476e7170213ad1eb48b0bb5a0bec6c1d0931abeb6a3650b537a5cee50d8a5917"
SNAPSHOT_SHA="93c4f0e4aa75bb1a33fad97a3afb1e59ec47ad377d7ab3b0982faf3a88ac156e"
SNAPSHOT=Path(__file__).with_name("prior_multidomain_provenance.json")

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20),b""):h.update(chunk)
    return h.hexdigest()

def resolve_archive(preferred,roots,expected,required=True):
    """Find an exact hash match, including numbered/renamed download copies."""
    preferred=Path(preferred)
    seen=set();wrong=[]
    def match(p):
        try:
            p=p.resolve()
            if p in seen or not p.is_file():return None
            seen.add(p)
            if digest(p)==expected:return p
            wrong.append(str(p))
        except OSError as e:
            wrong.append(f"{p}: {e}")
        return None
    p=match(preferred)
    if p:return p
    stem=preferred.stem.casefold()
    prune={".git",".venv",".venv-sam3","__pycache__","node_modules","private","weights",
           "public_archives","training","wandb",".ipynb_checkpoints",".cache"}
    for root in roots:
        if not Path(root).is_dir():continue
        for here,dirs,files in os.walk(root,followlinks=False):
            dirs[:]=sorted(d for d in dirs if d not in prune and not d.startswith("."))
            for name in sorted(files):
                if name.lower().endswith(".zip") and stem in Path(name).stem.casefold():
                    p=match(Path(here)/name)
                    if p:return p
    if required:
        raise FileNotFoundError("Required audited archive not found: "+preferred.name+
          ". Searched "+", ".join(map(str,roots))+
          ". Mismatched copies: "+(", ".join(wrong) if wrong else "none")+
          ". Restore the exact original archive; do not substitute a partial run.")
    if wrong:print("Optional archive copies do not match; using pinned provenance only:",wrong,flush=True)
    return None

def load_multidomain(path=None):
    """Return exactly the earlier aggregate fields consumed by the new study."""
    from multidomain_research.development import verify_archive
    if digest(SNAPSHOT)!=SNAPSHOT_SHA:raise ValueError("Pinned prior provenance changed")
    s=json.loads(SNAPSHOT.read_text())
    if s["archive_sha256"]!=MULTI_SHA:raise ValueError("Prior archive SHA mismatch")
    m=s["manifest"];count=s["candidate_records"]
    mode="audited_aggregate_snapshot_original_zip_not_reverified_on_this_machine"
    if path is not None:
        with verify_archive(Path(path),MULTI_SHA) as z:
            mb=z.read("manifest.json");pb=z.read("locked_multidomain_policy.json")
            old=json.loads(mb);p=json.loads(pb)
            if hashlib.sha256(mb).hexdigest()!=s["manifest_sha256"] or hashlib.sha256(pb).hexdigest()!=s["locked_policy_sha256"]:
                raise ValueError("Prior manifest/policy changed")
            if (old["status"]!=m["status"] or old["policy_sha256"]!=m["policy_sha256"]
                or old["development_cross_screen"]!=m["development_cross_screen"]
                or old["cohorts"]["oasbud"]["release"]["archive_sha256"]!=m["cohorts"]["oasbud"]["release"]["archive_sha256"]
                or p["candidate_records"]!=count):raise ValueError("Prior provenance differs")
            mode="original_archive_and_all_payloads_verified"
    print("Multidomain evidence:",mode,flush=True)
    return m,count,dict(mode=mode,original_archive_sha256=MULTI_SHA,snapshot_sha256=SNAPSHOT_SHA)
