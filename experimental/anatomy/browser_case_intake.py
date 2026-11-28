"""Local bridge from GEO-C08 browser case TAR to existing Python research engines.
No automatic approval, solver execution, patient transfer or anatomical relabelling.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import numpy as np
import nibabel as nib
from computational_assets import file_hash
from anatomical_branch_graph import MAX_VOXELS
from tetrahedral_domain import MAX_GRID

ASSETS={"source.nii","mask.raw","mask.json","airspace-labels.raw","airspace-labels.json",
 "fissure-score.raw","fissure-regions.raw","fissure-evidence.json","airway-candidate.raw",
 "airway-candidate.json","vascular-score.raw","vascular-labels.raw","vascular-scale.raw",
 "vascular-evidence.json","quantitative-fields.f32","quantitative-ct.json",
 "airspace-candidate.glb","reconstruction.json","integrated-case.json"}
HASH=re.compile(r"[0-9a-f]{64}")
def require(ok,message):
    if not ok:raise ValueError(message)
def read_json(path):
    require(path.stat().st_size<=32*1024*1024,"Metadata budget exceeded")
    return json.loads(path.read_text(encoding="utf-8"))
def unpack(archive,stage):
    # Only exact allowlisted regular members, no tar.extract() or paths.
    names=set();total=0
    with tarfile.open(archive,"r:") as tar:
        for m in tar:
            require(m.name in ASSETS|{"case-report.json"} and m.name not in names and m.isfile() and not m.issparse(),"Unexpected archive entry")
            require(0<m.size<=800*1024*1024,"Archive member budget exceeded")
            total+=m.size;require(total<=2*1024**3,"Archive budget exceeded")
            with tar.extractfile(m) as src,(stage/m.name).open("xb") as out:shutil.copyfileobj(src,out,1024*1024)
            require((stage/m.name).stat().st_size==m.size,"Truncated archive member")
            names.add(m.name)
    require(names==ASSETS|{"case-report.json"},"Incomplete case archive")
    report=read_json(stage/"case-report.json");assets=report["assets"];ct=report["source_sha256"]
    require(report.get("schema")=="pulmo.local-computational-case/1" and report.get("processing_profile")=="GEO-C08" and isinstance(ct,str) and HASH.fullmatch(ct) and report["case_id"]=="ct-"+ct and report.get("clinical_navigation_allowed") is False,"Unsupported case report")
    require(set(assets)==ASSETS,"Unexpected asset inventory")
    for name,meta in assets.items():
        p=stage/name
        require(meta["bytes"]==p.stat().st_size and meta["sha256"]==file_hash(p),"Asset integrity mismatch: "+name)
    require(assets["source.nii"]["sha256"]==ct,"Source identity mismatch")
    reg=read_json(stage/"integrated-case.json")
    require(reg["schema"]=="pulmo.integrated-case/1" and reg["source_sha256"]==ct and reg["case_id"]==report["case_id"] and reg["solver_ready"] is False and reg["clinical_navigation_allowed"] is False,"Invalid integrated registry")
    prov=reg["provenance"]
    require(len(prov)==len(ASSETS)-1 and {p["asset"] for p in prov}==ASSETS-{"integrated-case.json"},"Invalid provenance coverage")
    for p in prov:
        require(p["sha256"]==assets[p["asset"]]["sha256"] and all(x["asset"] in assets and x["sha256"]==assets[x["asset"]]["sha256"] for x in p["parents"]),"Invalid provenance digest")
    ci=nib.load(str(stage/"source.nii"));a,code=ci.get_sform(coded=True);q,qcode=ci.get_qform(coded=True)
    require(len(ci.shape)==3 and np.prod(ci.shape)<=100_000_000 and code and ci.header.get_xyzt_units()[0]=="mm" and (not qcode or np.allclose(q,a,rtol=0,atol=1e-4)),"Unsupported physical CT frame")
    frame=reg["frames"]["native"]
    require(list(ci.shape)==frame["shape"] and np.allclose(a,frame["voxel_to_ras_mm"],rtol=0,atol=1e-4),"Registry frame mismatch")
    for name in ("mask.raw","airway-candidate.raw","airspace-labels.raw"):
        require((stage/name).stat().st_size==np.prod(ci.shape),"Native mask size mismatch")
    binary=np.memmap(stage/"mask.raw",dtype=np.uint8,mode="r",shape=ci.shape,order="F")
    labels=np.memmap(stage/"airspace-labels.raw",dtype=np.uint8,mode="r",shape=ci.shape,order="F")
    airway=np.memmap(stage/"airway-candidate.raw",dtype=np.uint8,mode="r",shape=ci.shape,order="F")
    require(np.max(binary)<=1 and np.max(airway)<=1 and np.max(labels)<=4 and np.array_equal(binary!=0,labels!=0),"Native mask support mismatch")
    return report,reg,ci,a,binary,airway

def prepare(archive,output,*,selection=None):
    """Optionally select candidate 'lung' or 'airway_lumen' explicitly.
    Creates a plan, never runs it or approves the candidate.
    """
    out=Path(output).resolve();require(not out.exists(),"Choose a new output directory")
    require(selection in (None,"lung","airway_lumen"),"Explicit supported candidate selection required")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".browser-case-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir();source=stage/"source";source.mkdir()
        report,reg,ci,a,binary,airway=unpack(Path(archive),source)
        receipt={"schema":"pulmo.browser-case-intake/1","source_sha256":report["source_sha256"],"registry_sha256":report["assets"]["integrated-case.json"]["sha256"],
                 "selection":selection,"state":"VERIFIED_ARCHIVE","solver_ready":False,"clinical_navigation_allowed":False}
        if selection:
            mask=binary if selection=="lung" else airway
            require(np.any(mask),"Selected candidate is empty")
            # Tight rectangular crop with one-voxel margin; no resampling.
            bounds=[]
            for axis in range(3):
                ix=np.flatnonzero(np.any(mask,axis=tuple(i for i in range(3) if i!=axis)))
                bounds.append((max(0,int(ix[0])-1),min(ci.shape[axis],int(ix[-1])+2)))
            shape=[hi-lo for lo,hi in bounds];limit=MAX_GRID if selection=="lung" else MAX_VOXELS
            receipt.update({"crop_bounds_vox":bounds,"crop_shape":shape,"grid_limit":limit})
            if min(shape)<3 or np.prod(shape)>limit:
                receipt.update({"state":"PREPARATION_REQUIRED","reason":"Exact crop exceeds engine grid limit; choose an explicit smaller ROI or validated resampling workflow"})
            else:
                sl=tuple(slice(lo,hi) for lo,hi in bounds);aff=a.copy();aff[:3,3]=a[:3,:3]@np.array([lo for lo,hi in bounds])+a[:3,3]
                hu=np.asarray(ci.dataobj[sl],dtype=np.float64);m=np.asarray(mask[sl],dtype=np.uint8)
                require(np.isfinite(hu).all(),"Nonfinite crop intensity")
                for name,data in (("candidate-ct.nii",hu),("candidate-mask.nii",m)):
                    im=nib.Nifti1Image(data,aff);im.set_sform(aff,code=1);im.set_qform(None,code=0);im.header.set_xyzt_units("mm");nib.save(im,str(source/name))
                op="numerical_domain" if selection=="lung" else "branch_geometry"
                params={"structure":selection}
                if selection=="lung":params["volume_mesh"]=False
                plan={"schema":"pulmo.execution-plan/1","case_id":"ct-"+report["source_sha256"][:32],
                      "sources":{"ct":{"path":"candidate-ct.nii","sha256":file_hash(source/"candidate-ct.nii")},"mask":{"path":"candidate-mask.nii","sha256":file_hash(source/"candidate-mask.nii")}},
                      "stages":[{"id":"prepare_geometry","operation":op,"inputs":{"ct":{"source":"ct"},"mask":{"source":"mask"}},"parameters":params}]}
                (stage/"execution-plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False))
                receipt.update({"state":"PLAN_PREPARED_APPROVAL_REQUIRED","operation":op,"crop_voxel_to_ras_mm":aff.tolist(),"plan":"execution-plan.json"})
        # Release memmaps before atomic directory rename, including on Windows.
        del binary,airway,ci
        (stage/"intake-receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False))
        require(not out.exists(),"Output appeared during intake");stage.rename(out)
    return receipt

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive");p.add_argument("output");p.add_argument("--selection",choices=("lung","airway_lumen"))
    a=p.parse_args();print(json.dumps(prepare(a.archive,a.output,selection=a.selection),indent=2))
