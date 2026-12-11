"""Run provenance: code version, data version, environment. Written to run_metadata.json."""

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Dict, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(*args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", REPO_ROOT, *args], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def git_info() -> Dict:
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        # True means the run used code that differs from the recorded commit
        "dirty": bool(status) if status is not None else None,
        "dirty_files": status.splitlines()[:50] if status else [],
    }


def environment_info() -> Dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("torch", "torchvision", "transformers", "albumentations", "numpy",
                 "scipy", "sklearn", "PIL"):
        try:
            mod = __import__(name)
            info[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            info[name] = None
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["cudnn_deterministic"] = torch.backends.cudnn.deterministic
    except Exception:
        pass
    return info


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
