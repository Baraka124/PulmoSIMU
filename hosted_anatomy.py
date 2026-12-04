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
from airway_spatial_evidence import run as spatial_evidence
from airway_passage_bounds import run as passage_bounds
from numerical_domain_workflow import run as domain
from tetrahedral_domain import MAX_GRID,MAX_FOREGROUND
from anatomical_branch_graph import MAX_VOXELS
from study_worker import validate_ct
from pulmonary_mask_evidence import publish as pulmonary_evidence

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
    # Independent native-grid QC is supplementary; never fabricate a replacement
    # airway or discard a valid provider airway because lung candidate QC is unavailable.
    evidence_dir=out/"pulmonary-evidence"
    try:
        qc=pulmonary_evidence(ct,mask,evidence_dir)
        report["pulmonary_evidence"]={"state":"REVIEW_PENDING",
            "quality_sha256":sha(evidence_dir/"quality.json"),
            "candidate_state":qc["lung_field_candidate"]["state"]}
    except (ValueError,RuntimeError,OSError,MemoryError):
        if evidence_dir.is_dir(): shutil.rmtree(evidence_dir)
        report["pulmonary_evidence"]={"state":"BLOCKED","reason":"MASK_QC_OR_RESOURCE_LIMIT"}
    transform=np.eye(4)
    transform[:3,3]=[lo for lo,_ in bounds]
    a=affine@transform
    report["crop_voxel_to_ras_mm"]=a.tolist()
    # Morphometry needs the original physical sampling support, not merely
    # the tight mask bounds used by the numerical mesh.
    spacing=np.linalg.norm(affine[:3,:3],axis=0)
    branch_bounds=[(max(0,lo-int(np.ceil(8/s))-1),min(data.shape[i],hi+int(np.ceil(8/s))+1))
                   for i,((lo,hi),s) in enumerate(zip(bounds,spacing))]
    branch_shape=[hi-lo for lo,hi in branch_bounds]
    report["branch_crop_bounds_ijk"]=branch_bounds
    report["branch_crop_shape"]=branch_shape
    def crop_pair(bounds,folder):
        region=tuple(slice(lo,hi) for lo,hi in bounds)
        transform=np.eye(4);transform[:3,3]=[lo for lo,_ in bounds]
        frame=affine@transform
        folder.mkdir()
        for name,arr in [("ct",np.asarray(ci.dataobj[region],dtype=np.float32)),("mask",data[region])]:
            im=nib.Nifti1Image(arr,frame);im.header.set_xyzt_units("mm")
            im.set_sform(frame,code=1);im.set_qform(None,code=0)
            nib.save(im,str(folder/(name+".nii")))
        return folder/"ct.nii",folder/"mask.nii"
    if int(np.prod(branch_shape))<=MAX_VOXELS and min(branch_shape)>=3:
        bc,bm=crop_pair(branch_bounds,out/"branch-crop")
        report["branch_crop_ct_sha256"]=sha(bc);report["branch_crop_mask_sha256"]=sha(bm)
        try:
            result=branches(bc,bm,out/"branches",structure="airway_lumen")
            report["branches"]={"state":"REVIEW_PENDING","branch_count":result["branch_count"],
                "estimated_section_count":result["estimated_section_count"],"section_count":result["section_count"]}
        except (ValueError,RuntimeError):
            report["branches"]={"state":"BLOCKED","reason":"BRANCH_ENGINE_REJECTED_MASK"}
    else:
        report["branches"]={"state":"BLOCKED","reason":"GRID_BUDGET"}
    if report["branches"]["state"]=="REVIEW_PENDING":
        try:
            evidence=spatial_evidence(out,data,affine,report)
            report["branches"]["spatial_evidence"]="REVIEW_PENDING" if evidence["all_nodes_inside_mask"] and evidence["all_surface_vertices_match"] and evidence["all_sampled_edges_supported"] else "DISCREPANCIES"
            try:
                passage_bounds(out,data,affine,report,evidence)
                report["branches"]["passage_bounds"]="REVIEW_PENDING"
            except (ValueError,RuntimeError,KeyError,TypeError,OSError,np.linalg.LinAlgError):
                report["branches"]["passage_bounds"]="UNAVAILABLE"
        except (ValueError,RuntimeError,KeyError,TypeError,OSError,np.linalg.LinAlgError):
            report["branches"]["spatial_evidence"]="UNAVAILABLE"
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
        if grid<=MAX_GRID:
            volume=count<=MAX_FOREGROUND
            try:
                domain(ct_crop,mask_crop,out/"domain",structure="airway_lumen",volume_mesh=volume)
                report["domain"]={"state":"REVIEW_PENDING" if volume else "SURFACE_ONLY",
                                  "volume_mesh":volume,"reason":None if volume else "FOREGROUND_BUDGET"}
                if volume:
                    with np.load(out/"domain"/"volume-mesh.npz",allow_pickle=False) as z:
                        nodes=z["nodes_ras_mm"];tets=z["tetrahedra"];faces=z["boundary_triangles"]
                    if len(tets)<=12000 and len(nodes)<=20000:
                        tri=nodes[faces];center=tri.mean(axis=1)
                        av=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])/2
                        area=np.linalg.norm(av,axis=1)
                        write(out/"domain"/"boundary-face-index.json",{"schema":"pulmo.boundary-face-index/1",
                            "mesh_sha256":sha(out/"domain"/"volume-mesh.npz"),"coordinate_units":"mm",
                            "face_count":len(faces),"centroid_ras_mm":center.tolist(),
                            "area_mm2":area.tolist(),"outward_normal_ras":(av/area[:,None]).tolist(),
                            "boundary_conditions_assigned":False})
                        report["domain"]["boundary_face_index"]=True
                    else:
                        report["domain"]["boundary_face_index"]=False
                        report["domain"]["solver_budget_exceeded"]=True
            except (ValueError,RuntimeError):
                report["domain"]={"state":"BLOCKED","reason":"DOMAIN_ENGINE_REJECTED_MASK"}
        else:
            report["domain"]={"state":"BLOCKED","reason":"GRID_BUDGET"}
    else:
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

