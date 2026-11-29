"""AUT-C06/C07: source-bound airway reconstruction and bounded numerical domains."""
import json
import os
from pathlib import Path
import resource
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"experimental"/"anatomy"))
import numpy as np
import nibabel as nib
from segmentation_pipeline import prepare,load_source,sha
from anatomy_fidelity import run as reconstruct
from branch_geometry_workflow import run as branches
from numerical_domain_workflow import run as domain
from tetrahedral_domain import MAX_GRID,MAX_FOREGROUND
from anatomical_branch_graph import MAX_VOXELS
from study_worker import validate_ct

def write(path,value):
    path.write_text(json.dumps(value,allow_nan=False,indent=2))

def geometry(ct,mask,out):
    """Exact crop of the original voxel grid; no interpolation or decimation."""
    data,affine=load_source(ct,mask)
    ci=validate_ct(ct)
    if not data.any():
        raise ValueError("Empty airway mask")
    mi=nib.load(str(mask))
    q,qc=mi.get_qform(coded=True)
    s,_=mi.get_sform(coded=True)
    if qc and not np.allclose(q,s,atol=1e-4,rtol=0):
        raise ValueError("Conflicting mask frames")
    # Geometry provenance requires tighter identity than legacy mask preparation.
    if not np.allclose(s,affine,atol=1e-4,rtol=0):
        raise ValueError("Mask physical frame mismatch")
    out.mkdir()
    prepare(ct,mask,"airway_lumen","TotalSegmentator:lung_vessels","2.13.0",out/"airway-mask")
    reconstruct(ct,out/"airway-mask",out/"airway-surface")
    import shutil
    shutil.copyfile(mask,out/"airway.nii.gz")
    count=int(np.count_nonzero(data))
    bounds=[]
    for axis in range(3):
        occupied=np.flatnonzero(np.any(data,axis=tuple(i for i in range(3) if i!=axis)))
        bounds.append((max(0,int(occupied[0])-1),min(data.shape[axis],int(occupied[-1])+2)))
    shape=[hi-lo for lo,hi in bounds]
    grid=int(np.prod(shape))
    report={"schema":"pulmo.hosted-geometry/1","structure":"airway_lumen",
            "ct_sha256":sha(ct),"mask_sha256":sha(mask),"foreground_voxels":count,
            "source_shape":list(data.shape),"crop_bounds_ijk":bounds,"crop_shape":shape,
            "resampling":False,"review":"PENDING","solver_ready":False,
            "clinical_navigation_allowed":False,"branches":{"state":"NOT_RUN"},
            "domain":{"state":"NOT_RUN"}}
    transform=np.eye(4)
    transform[:3,3]=[lo for lo,_ in bounds]
    a=affine@transform
    report["crop_voxel_to_ras_mm"]=a.tolist()
    if grid<=MAX_VOXELS and min(shape)>=3:
        region=tuple(slice(lo,hi) for lo,hi in bounds)
        crop=out/"crop"
        crop.mkdir()
        # Calibrated float values retained without interpolation.
        for name,arr in [("ct",np.asarray(ci.dataobj[region],dtype=np.float32)),("mask",data[region])]:
            im=nib.Nifti1Image(arr,a)
            im.header.set_xyzt_units("mm")
            im.set_sform(a,code=1)
            im.set_qform(None,code=0)
            nib.save(im,str(crop/(name+".nii")))
        ct_crop=crop/"ct.nii";mask_crop=crop/"mask.nii"
        report["crop_ct_sha256"]=sha(ct_crop);report["crop_mask_sha256"]=sha(mask_crop)
        try:
            result=branches(ct_crop,mask_crop,out/"branches",structure="airway_lumen")
            report["branches"]={"state":"REVIEW_PENDING","branch_count":result["branch_count"]}
        except (ValueError,RuntimeError):
            report["branches"]={"state":"BLOCKED","reason":"BRANCH_ENGINE_REJECTED_MASK"}
        if grid<=MAX_GRID:
            volume=count<=MAX_FOREGROUND
            try:
                domain(ct_crop,mask_crop,out/"domain",structure="airway_lumen",volume_mesh=volume)
                report["domain"]={"state":"REVIEW_PENDING" if volume else "SURFACE_ONLY",
                                  "volume_mesh":volume,"reason":None if volume else "FOREGROUND_BUDGET"}
            except (ValueError,RuntimeError):
                report["domain"]={"state":"BLOCKED","reason":"DOMAIN_ENGINE_REJECTED_MASK"}
        else:
            report["domain"]={"state":"BLOCKED","reason":"GRID_BUDGET"}
    else:
        report["branches"]={"state":"BLOCKED","reason":"GRID_BUDGET"}
        report["domain"]={"state":"BLOCKED","reason":"GRID_BUDGET"}
    write(out/"geometry.json",report)
    return report

def main():
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(512*1024**2,512*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(240,245))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.umask(0o077)
    ct,mask,out=map(Path,sys.argv[1:])
    geometry(ct,mask,out)

if __name__=="__main__":
    main()
