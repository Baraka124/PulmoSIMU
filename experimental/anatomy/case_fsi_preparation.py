"""Prepare disjoint fluid/tissue voxel-cell domains in one native CT frame.
A reviewed aligned tissue mask is required: the airspace mask is not a wall.
No automatic tissue synthesis or physiological boundary assignment.
"""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import nibabel as nib
from browser_case_intake import unpack,require,read_json
from computational_assets import file_hash
from numerical_domain_workflow import run as domain
from fsi_interface import match
from case_domain_preparation import slices

def discover(fluid,solid,affine):
    x,t,f=fluid;y,s,g=solid
    inv=np.linalg.inv(affine)
    def key(v):
        q=2*(v@inv[:3,:3].T+inv[:3,3]);r=np.rint(q)
        require(np.allclose(q,r,atol=1e-6,rtol=0),"Nonconforming lattice vertices")
        return tuple(sorted(map(tuple,r.astype(int))))
    other={key(y[face]):j for j,face in enumerate(g)}
    require(len(other)==len(g),"Repeated solid face")
    pairs=[]
    for i,face in enumerate(f):
        j=other.get(key(x[face]))
        if j is not None:pairs.append([i,j])
    interface=match(fluid,solid,pairs)
    tri=x[f[interface["fluid_faces"]]]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    seam=np.intersect1d(interface["fluid_nodes"],np.unique(f[np.setdiff1d(np.arange(len(f)),interface["fluid_faces"])]))
    seam_solid=interface["solid_nodes"][np.searchsorted(interface["fluid_nodes"],seam)]
    return {"face_pairs":pairs,"area_mm2":float(area.sum()),"solid_seam_node_ids":seam_solid.tolist(),
            "fluid_interface_node_ids":interface["fluid_nodes"].tolist(),"solid_interface_node_ids":interface["solid_nodes"].tolist()}

def prepare(archive,tissue_mask,output,*,roi,tissue_sha256,operator_tissue_attested):
    require(operator_tissue_attested is True,"Explicit reviewed tissue mask required")
    tissue=Path(tissue_mask).resolve(strict=True);require(file_hash(tissue)==tissue_sha256,"Tissue mask digest mismatch")
    out=Path(output).resolve();require(not out.exists(),"Choose new output")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fsi-preparation-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir();src=stage/"source";src.mkdir()
        report,reg,ct,a,binary,airway=unpack(Path(archive),src)
        mi=nib.load(str(tissue));b,bc=mi.get_sform(coded=True);q,qc=mi.get_qform(coded=True)
        require(mi.shape==ct.shape and bc and mi.header.get_xyzt_units()[0]=="mm" and np.allclose(b,a,atol=1e-4,rtol=0) and (not qc or np.allclose(q,b,atol=1e-4,rtol=0)),"Tissue mask native frame mismatch")
        require(isinstance(roi,list) and len(roi)==3 and all(isinstance(v,list) and len(v)==2 and all(type(i) is int for i in v) and 0<=v[0]<v[1]<=ct.shape[k] for k,v in enumerate(roi)),"Explicit valid native ROI required")
        shape=[hi-lo for lo,hi in roi];require(min(shape)>=3 and np.prod(shape)<=2_000_000,"ROI exceeds grid budget")
        sl=slices(roi);f=np.array(airway[sl],dtype=np.uint8);s=np.asarray(mi.dataobj[sl])
        require(np.all((s==0)|(s==1)),"Binary reviewed tissue ROI required")
        s=s.astype(np.uint8)
        require(0<int(f.sum())<=2000//6 and 0<int(s.sum())<=3000//6,"ROI exceeds coupled element budget or empty")
        require(not np.any(f&s),"Fluid and solid overlap")
        hu=np.asarray(ct.dataobj[sl],dtype=np.float64);require(np.isfinite(hu).all(),"Nonfinite CT crop")
        aff=a.copy();aff[:3,3]=a[:3,:3]@np.array([lo for lo,_ in roi])+a[:3,3]
        for name,data in (("coupled-ct.nii",hu),("fluid-mask.nii",f),("solid-mask.nii",s)):
            im=nib.Nifti1Image(data,aff);im.set_sform(aff,code=1);im.set_qform(None,code=0);im.header.set_xyzt_units("mm");nib.save(im,str(src/name))
        meshes=[];meta={}
        for role,kind in (("fluid","airway_lumen"),("solid","lung")):
            folder=stage/role;m=domain(src/"coupled-ct.nii",src/(role+"-mask.nii"),folder,structure=kind)
            require(m["volume_quality"]["candidate_domain_topology_ok"] and m["volume_quality"]["face_connected_components"]==1,"Single manifold domain required")
            with np.load(folder/"volume-mesh.npz",allow_pickle=False) as z:meshes.append(tuple(z[k] for k in ("nodes_ras_mm","tetrahedra","boundary_triangles")))
            meta[role]={"manifest_sha256":file_hash(folder/"domain.json"),"mesh_sha256":m["assets"]["volume-mesh.npz"]["sha256"],"tetrahedra":m["volume_quality"]["tetrahedra"]}
        interface=discover(*meshes,aff);require(file_hash(tissue)==tissue_sha256,"Tissue changed during preparation")
        (stage/"interface.json").write_text(json.dumps(interface,indent=2,allow_nan=False))
        result={"schema":"pulmo.case-fsi-preparation/1","source_sha256":report["source_sha256"],"registry_sha256":report["assets"]["integrated-case.json"]["sha256"],
                "airway_mask_sha256":report["assets"]["airway-candidate.raw"]["sha256"],"reviewed_tissue_source_sha256":tissue_sha256,
                "native_crop_bounds":roi,"crop_voxel_to_ras_mm":aff.tolist(),"domains":meta,"interface_sha256":file_hash(stage/"interface.json"),
                "interface_area_mm2":interface["area_mm2"],"interface_faces":len(interface["face_pairs"]),"reference_voxel_overlap":0,
                "crop_assets":{n:file_hash(src/n) for n in ("coupled-ct.nii","fluid-mask.nii","solid-mask.nii")},
                "state":"INTERFACE_REVIEW_REQUIRED","solver_ready":False,"clinical_navigation_allowed":False}
        (stage/"fsi-preparation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        del binary,airway,ct,mi
        require(not out.exists(),"Output appeared");stage.rename(out)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("archive","tissue_mask","output","config_json"):p.add_argument(n)
    a=p.parse_args();print(json.dumps(prepare(a.archive,a.tissue_mask,a.output,**json.loads(Path(a.config_json).read_text())),indent=2))
