"""Offline multi-mask spatial analysis. Inputs are regional, independently reviewed claims."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import nibabel as nib
from computational_assets import file_hash
from thoracic_geometry import analyze,MAX_GRID
from segmentation_pipeline import KINDS

def run(ct,structures,output):
    if not isinstance(structures,dict) or not 2<=len(structures)<=len(KINDS) or not set(structures)<=set(KINDS):
        raise ValueError("At least two supported anatomical masks required")
    ct=Path(ct).resolve(strict=True);out=Path(output).resolve()
    if out.exists():raise ValueError("New output required")
    hashes={ct:file_hash(ct)}
    ci=nib.load(str(ct))
    a,ac=ci.get_sform(coded=True)
    if len(ci.shape)!=3 or min(ci.shape)<3 or np.prod(ci.shape)>MAX_GRID or not ac:
        raise ValueError("Bounded physical CT grid required")
    def check(im):
        s,sc=im.get_sform(coded=True);q,qc=im.get_qform(coded=True)
        if im.shape!=ci.shape or not sc or im.header.get_xyzt_units()[0]!="mm" or not np.allclose(s,a,rtol=0,atol=1e-4) or (qc and not np.allclose(s,q,rtol=0,atol=1e-4)):
            raise ValueError("Unambiguous common mm grid required")
    check(ci)
    data={};provenance={}
    for name,item in structures.items():
        if not isinstance(item,dict) or set(item)!={"mask_path","roi"}:raise ValueError("Explicit mask path and evaluated ROI required")
        p=Path(item["mask_path"]).resolve(strict=True)
        if p==ct or p in hashes:raise ValueError("Distinct structure mask files required")
        h=file_hash(p);hashes[p]=h
        im=nib.load(str(p));check(im)
        data[name]={"mask":np.asarray(im.dataobj),"roi":item["roi"]}
        provenance[name]={"mask_sha256":h,"roi":item["roi"]}
    report=analyze(data,a)
    if any(file_hash(p)!=h for p,h in hashes.items()):raise ValueError("Source changed during analysis")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".thoracic-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        report.update(ct_sha256=hashes[ct],shape=list(ci.shape),voxel_to_ras_mm=a.tolist(),source_masks=provenance)
        p=stage/"thoracic-relationships.json"
        p.write_text(json.dumps(report,indent=2,allow_nan=False))
        manifest={"schema":"pulmo.thoracic-geometry-package/1","ct_sha256":hashes[ct],
            "structure_count":len(data),"pair_count":len(report["pairwise_geometry"]),"source_masks":provenance,
            "coordinate_units":"RAS mm","assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size}},
            "clinical_navigation_allowed":False,"review":"PENDING"}
        (stage/"thoracic-geometry.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if out.exists():raise ValueError("Output appeared during analysis")
        stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ct");p.add_argument("structures_json");p.add_argument("output")
    a=p.parse_args()
    print(json.dumps(run(a.ct,json.loads(Path(a.structures_json).read_text()),a.output),indent=2))
