"""Build-only provisioning of the versioned CPU airway provider.
Never invoked by an HTTP request or on a patient input.
"""
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys

HOME=Path("/opt/pulmo-model/weights")
MANIFEST=Path("/opt/pulmo-model/manifest.json")
VERSION="2.13.0"
IDS=(117,297)

def inventory():
    assets={}
    for p in sorted(HOME.rglob("*")):
        if p.is_symlink(): raise ValueError("Unexpected model symlink")
        if p.is_file():
            with p.open("rb") as stream: digest=hashlib.file_digest(stream,"sha256").hexdigest()
            assets[p.relative_to(HOME).as_posix()]={"sha256":digest,"bytes":p.stat().st_size}
    if not assets or sum(v["bytes"] for v in assets.values())>4*1024**3:
        raise ValueError("Model asset budget")
    for i in IDS:
        matches=[name for name in assets if any(part.startswith(f"Dataset{i:03d}_") for part in Path(name).parts)]
        if not any(name.endswith("fold_0/checkpoint_final.pth") for name in matches) or not any(name.endswith("plans.json") for name in matches) or not any(name.endswith("dataset.json") for name in matches):
            raise ValueError(f"Incomplete model {i}")
    return assets

def versions():
    return {name:md.version(name) for name in ("TotalSegmentator","torch","torchvision","nnunetv2","numpy","nibabel")}

def main():
    if md.version("TotalSegmentator")!=VERSION: raise RuntimeError("Wrong provider version")
    import torch
    if md.version("torch")!="2.7.1+cpu" or md.version("torchvision")!="0.22.1+cpu" or torch.version.cuda is not None: raise RuntimeError("CPU-only torch required")
    import torchvision
    from totalsegmentator.config import setup_totalseg,setup_nnunet,set_config_key
    from totalsegmentator.libs import download_pretrained_weights
    from totalsegmentator.map_to_binary import class_map
    if not {"lung_airways","lung_arteries","lung_veins","lung_airways_wall"}<=set(class_map["lung_vessels"].values()): raise RuntimeError("Wrong label contract")
    lung_labels={10:"lung_upper_lobe_left",11:"lung_lower_lobe_left",12:"lung_upper_lobe_right",13:"lung_middle_lobe_right",14:"lung_lower_lobe_right"}
    if any(class_map["total"].get(i)!=name for i,name in lung_labels.items()):raise RuntimeError("Wrong total-fast lung labels")
    HOME.mkdir(parents=True,exist_ok=True)
    os.environ["TOTALSEG_HOME_DIR"]=str(HOME)
    setup_totalseg()
    setup_nnunet()
    set_config_key("send_usage_stats",False)
    for task in IDS: download_pretrained_weights(task)
    # Config is per process at runtime; do not package a build session identifier.
    config=HOME/"config.json"
    if config.exists(): config.unlink()
    weights=inventory()
    manifest={"schema":"pulmo.model-manifest/1","provider":"TotalSegmentator","version":VERSION,
              "task":"lung_vessels","task_ids":list(IDS),"device":"cpu","packages":versions(),
              "assets":weights,"source":"upstream provider release downloads","clinical_validation":False}
    MANIFEST.write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
    print("PULMO_MODEL_BUILD: VERIFIED_ASSET_INVENTORY",flush=True)

if __name__=="__main__": main()

