"""Verify immutable build assets using the independent scientific runtime."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import stat

ROOT=Path("/opt/pulmo-model")
MANIFEST=ROOT/"manifest.json"
WEIGHTS=ROOT/"weights"
PYTHON=ROOT/"venv/bin/python"

def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

@lru_cache(maxsize=1)
def readiness():
    if not MANIFEST.is_file():
        return {"state":"NOT_INSTALLED","ready":False}
    try:
        m=json.loads(MANIFEST.read_text())
        if m["schema"]!="pulmo.model-manifest/1" or m["version"]!="2.13.0" or m["task"]!="lung_vessels" or m["task_ids"]!=[117,297] or m["device"]!="cpu" or not PYTHON.is_file():
            raise ValueError()
        if m["packages"]["torch"]!="2.7.1+cpu" or m["packages"]["torchvision"]!="0.22.1+cpu": raise ValueError()
        files={}
        for p in WEIGHTS.rglob("*"):
            st=p.lstat()
            if p.is_symlink() or st.st_uid!=0 or st.st_mode&0o222: raise ValueError()
            if p.is_file(): files[p.relative_to(WEIGHTS).as_posix()]={"bytes":st.st_size,"sha256":digest(p)}
        if files!=m["assets"]: raise ValueError()
        for i in (117,297):
            if not any(f"Dataset{i:03d}_" in name and name.endswith("fold_0/checkpoint_final.pth") for name in files): raise ValueError()
        if MANIFEST.stat().st_uid!=0 or MANIFEST.stat().st_mode&0o222: raise ValueError()
        return {"state":"WEIGHTS_VERIFIED","ready":True,"manifest_sha256":digest(MANIFEST),"provider_version":m["version"],"task":m["task"],"device":"cpu"}
    except (ValueError,KeyError,TypeError,OSError):
        return {"state":"INTEGRITY_FAILURE","ready":False}
