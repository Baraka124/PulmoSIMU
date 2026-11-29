"""R2-M01: additional provider masks, source-linked regional branches and domains.
No arterial/venous connection, clinical interpretation or tissue constitutive model inferred.
"""
import json
import os
from pathlib import Path
import resource
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"experimental"/"anatomy"))
import nibabel as nib
import numpy as np
from segmentation_pipeline import load_source,sha
from branch_geometry_workflow import run as branch
from numerical_domain_workflow import run as domain
from tetrahedral_domain import MAX_GRID,MAX_FOREGROUND
from anatomical_branch_graph import MAX_VOXELS

REGIONS={"artery":("lung_arteries.nii.gz","pulmonary_artery"),
         "vein":("lung_veins.nii.gz","pulmonary_vein"),
         "airway-wall":("lung_airways_wall.nii.gz","airway_wall_candidate")}
REGION_BUDGET=256*1024**2

def one(ct,mask,output,structure):
    data,affine=load_source(ct,mask)
    im=nib.load(str(mask));q,qc=im.get_qform(coded=True);s,_=im.get_sform(coded=True)
    if qc and not np.allclose(q,s,atol=1e-4,rtol=0): raise ValueError("Conflicting mask frames")
    if not np.allclose(s,affine,atol=1e-4,rtol=0): raise ValueError("Mask frame mismatch")
    count=int(np.count_nonzero(data))
    output.mkdir()
    shutil.copyfile(mask,output/"mask.nii.gz")
    report={"schema":"pulmo.regional-geometry/1","structure":structure,
            "ct_sha256":sha(ct),"mask_sha256":sha(mask),"foreground_voxels":count,
            "review":"PENDING","clinical_navigation_allowed":False,
            "branches":{"state":"NOT_RUN"},"domain":{"state":"NOT_RUN"}}
    if not count:
        report["state"]="EMPTY_MASK"
    elif structure=="airway_wall_candidate":
        report["state"]="MASK_REVIEW_PENDING"
        report["note"]="Provider wall label only; not a validated mechanical wall or lung parenchyma."
    else:
        report["state"]="REGIONAL_REVIEW_PENDING"
        spacing=np.linalg.norm(affine[:3,:3],axis=0);bounds=[]
        for axis in range(3):
            occupied=np.flatnonzero(np.any(data,axis=tuple(i for i in range(3) if i!=axis)))
            margin=int(np.ceil(8/spacing[axis]))+1
            bounds.append((max(0,int(occupied[0])-margin),min(data.shape[axis],int(occupied[-1])+margin+1)))
        shape=[hi-lo for lo,hi in bounds];grid=int(np.prod(shape))
        report["crop_bounds_ijk"]=bounds;report["crop_shape"]=shape
        if grid<=MAX_VOXELS and min(shape)>=3:
            crop=output/"crop";crop.mkdir()
            region=tuple(slice(lo,hi) for lo,hi in bounds)
            t=np.eye(4);t[:3,3]=[lo for lo,_ in bounds];a=affine@t
            ci=nib.load(str(ct))
            for name,arr in [("ct",np.asarray(ci.dataobj[region],dtype=np.float32)),("mask",data[region])]:
                obj=nib.Nifti1Image(arr,a);obj.header.set_xyzt_units("mm");obj.set_sform(a,code=1);obj.set_qform(None,code=0)
                nib.save(obj,str(crop/(name+".nii")))
            c,m=crop/"ct.nii",crop/"mask.nii"
            report["crop_ct_sha256"]=sha(c);report["crop_mask_sha256"]=sha(m)
            try:
                r=branch(c,m,output/"branches",structure=structure)
                report["branches"]={"state":"REVIEW_PENDING","branch_count":r["branch_count"],"estimated_sections":r["estimated_section_count"]}
            except (ValueError,RuntimeError):
                report["branches"]={"state":"BLOCKED","reason":"BRANCH_ENGINE_REJECTED_MASK"}
            if grid<=MAX_GRID:
                try:
                    volume=count<=MAX_FOREGROUND
                    r=domain(c,m,output/"domain",structure=structure,volume_mesh=volume)
                    report["domain"]={"state":"REVIEW_PENDING" if volume else "SURFACE_ONLY","volume_mesh":volume}
                except (ValueError,RuntimeError):
                    report["domain"]={"state":"BLOCKED","reason":"DOMAIN_ENGINE_REJECTED_MASK"}
            else: report["domain"]={"state":"BLOCKED","reason":"GRID_BUDGET"}
        else:
            report["branches"]={"state":"BLOCKED","reason":"GRID_BUDGET"}
            report["domain"]={"state":"BLOCKED","reason":"GRID_BUDGET"}
    (output/"region.json").write_text(json.dumps(report,allow_nan=False))
    if sum(p.stat().st_size for p in output.rglob("*") if p.is_file())>REGION_BUDGET:
        raise ValueError("Regional output budget")
    return report

def main():
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(128*1024**2,128*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(240,245));resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.umask(0o077)
    ct,inf,out=map(Path,sys.argv[1:]);out.mkdir()
    states={}
    for name,(filename,structure) in REGIONS.items():
        dest=out/name;mask=inf/filename
        try:
            if mask.is_symlink() or not mask.is_file() or not 0<mask.stat().st_size<=128*1024**2: raise ValueError("Provider label unavailable")
            states[name]=one(ct,mask,dest,structure)
        except (ValueError,RuntimeError,OSError,MemoryError):
            if dest.is_dir(): shutil.rmtree(dest)
            states[name]={"state":"BLOCKED","reason":"REGIONAL_GEOMETRY_OR_RESOURCE_LIMIT","structure":structure}
    (out/"index.json").write_text(json.dumps({"schema":"pulmo.regional-index/1","ct_sha256":sha(ct),"regions":states,"review":"PENDING","clinical_navigation_allowed":False},allow_nan=False))

if __name__=="__main__": main()
