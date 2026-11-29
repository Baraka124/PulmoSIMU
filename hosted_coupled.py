"""R2-M01: bounded shared-grid airway / reviewed provider-wall candidate experiments.
No automatic material assignment, wall validation or physiological boundary inference.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from computational_assets import file_hash
from numerical_domain_workflow import run as domain
from case_fsi_preparation import discover
from segmentation_pipeline import load_source

def write(p,v):
    p.write_text(json.dumps(v,allow_nan=False,indent=2))

def inventory(root):
    return {p.relative_to(root).as_posix():{"sha256":file_hash(p),"bytes":p.stat().st_size}
            for p in sorted(root.rglob("*")) if p.is_file()}

def prepare(parent,out,cfg):
    parent=Path(parent);out=Path(out)
    required={"roi_ijk","normalized_sha256","airway_mask_sha256","wall_mask_sha256","operator_wall_candidate_attested"}
    if set(cfg)!=required or cfg["operator_wall_candidate_attested"] is not True: raise ValueError("Explicit wall candidate review required")
    ct=parent.parent/"normalized"/"source.nii";fm=parent/"airway.nii.gz";sm=parent/"regions"/"airway-wall"/"mask.nii.gz"
    sources={ct:cfg["normalized_sha256"],fm:cfg["airway_mask_sha256"],sm:cfg["wall_mask_sha256"]}
    if any(p.is_symlink() or not p.is_file() or file_hash(p)!=h for p,h in sources.items()): raise ValueError("Source identity mismatch")
    ci=nib.load(str(ct));a,ac=ci.get_sform(coded=True)
    roi=cfg["roi_ijk"]
    if not ac or not isinstance(roi,list) or len(roi)!=3 or any(not isinstance(b,list) or len(b)!=2 or any(type(x) is not int for x in b) or not 0<=b[0]<b[1]<=ci.shape[i] for i,b in enumerate(roi)): raise ValueError("Explicit native ROI required")
    shape=[hi-lo for lo,hi in roi]
    if min(shape)<3 or np.prod(shape)>2_000_000: raise ValueError("ROI budget")
    sl=tuple(slice(lo,hi) for lo,hi in roi)
    def read_mask(path):
        im=nib.load(str(path));b,bc=im.get_sform(coded=True);q,qc=im.get_qform(coded=True)
        if im.shape!=ci.shape or not bc or im.header.get_xyzt_units()[0]!="mm" or not np.allclose(a,b,atol=1e-4,rtol=0) or (qc and not np.allclose(q,b,atol=1e-4,rtol=0)): raise ValueError("Native mask alignment mismatch")
        d=np.asarray(im.dataobj[sl])
        if not np.all((d==0)|(d==1)): raise ValueError("Binary mask required")
        return d.astype(np.uint8)
    fluid,solid=read_mask(fm),read_mask(sm)
    if not 0<int(fluid.sum())<=2000//6 or not 0<int(solid.sum())<=3000//6 or np.any(fluid&solid): raise ValueError("Empty, oversized or overlapping domains")
    hu=np.asarray(ci.dataobj[sl],dtype=np.float32)
    if not np.isfinite(hu).all(): raise ValueError("Nonfinite CT")
    frame=a.copy();frame[:3,3]=a[:3,:3]@np.array([lo for lo,_ in roi])+a[:3,3]
    out.mkdir();source=out/"source";source.mkdir()
    for name,values in (("ct",hu),("fluid",fluid),("solid",solid)):
        im=nib.Nifti1Image(values,frame);im.header.set_xyzt_units("mm");im.set_sform(frame,code=1);im.set_qform(None,code=0);nib.save(im,str(source/(name+".nii")))
    domains={};meshes=[]
    for role,kind in (("fluid","airway_lumen"),("solid","airway_wall_candidate")):
        folder=out/role;m=domain(source/"ct.nii",source/(role+".nii"),folder,structure=kind)
        q=m["volume_quality"]
        if not q["candidate_domain_topology_ok"] or q["face_connected_components"]!=1: raise ValueError("Single manifold domain required")
        with np.load(folder/"volume-mesh.npz",allow_pickle=False) as z: x,t,f=(z[k] for k in ("nodes_ras_mm","tetrahedra","boundary_triangles"))
        meshes.append((x,t,f))
        domains[role]={"manifest_sha256":file_hash(folder/"domain.json"),"mesh_sha256":m["assets"]["volume-mesh.npz"]["sha256"],"nodes":len(x),"tetrahedra":len(t)}
        tri=x[f];av=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])/2;area=np.linalg.norm(av,axis=1)
        write(folder/"boundary-face-index.json",{"schema":"pulmo.boundary-face-index/1","mesh_sha256":domains[role]["mesh_sha256"],"coordinate_units":"mm","face_count":len(f),"centroid_ras_mm":tri.mean(axis=1).tolist(),"area_mm2":area.tolist(),"outward_normal_ras":(av/area[:,None]).tolist(),"boundary_conditions_assigned":False})
        write(folder/"node-index.json",{"schema":"pulmo.node-index/1","mesh_sha256":domains[role]["mesh_sha256"],"nodes_ras_mm":x.tolist()})
    # No fabricated contact: keep independent solid experiments available if
    # the candidate labels do not share a conforming face.
    try:
        interface=discover(*meshes,frame);interface_state="INTERFACE_REVIEW_REQUIRED"
    except ValueError:
        interface={"face_pairs":[],"reason":"NO_VALID_CONFORMING_INTERFACE"};interface_state="BLOCKED"
    write(out/"interface.json",interface)
    if any(file_hash(p)!=h for p,h in sources.items()): raise ValueError("Input changed")
    write(out/"experiment.json",cfg)
    receipt={"schema":"pulmo.hosted-coupled-preparation/1","anatomy_receipt_sha256":file_hash(parent/"anatomy-receipt.json"),
             "normalized_sha256":cfg["normalized_sha256"],"roi_ijk":roi,"domains":domains,"interface_state":interface_state,
             "interface_sha256":file_hash(out/"interface.json"),"reference_voxel_overlap":0,"assets":inventory(out),"review":"PENDING","clinical_navigation_allowed":False,
             "solid_interpretation":"Explicit operator-reviewed provider airway-wall candidate; not verified tissue material or parenchyma."}
    write(out/"coupled-preparation.json",receipt)
    return receipt

def execute(mode,parent,out,cfg):
    parent=Path(parent);out=Path(out)
    prep=parent/"coupled-preparation.json";meta=json.loads(prep.read_text())
    if meta["schema"]!="pulmo.hosted-coupled-preparation/1" or meta["review"]!="PENDING": raise ValueError("Prepared domain required")
    if any(not (parent/n).is_file() or (parent/n).is_symlink() or file_hash(parent/n)!=v["sha256"] or (parent/n).stat().st_size!=v["bytes"] for n,v in meta["assets"].items()): raise ValueError("Prepared domain integrity mismatch")
    if mode in ("linear_solid","hyperelastic_solid"):
        if mode=="linear_solid":
            from linear_solid_workflow import run
            name="elastic-experiment.json"
        else:
            from hyperelastic_solid_workflow import run
            name="hyperelastic-experiment.json"
        result=run(parent/"solid",out,cfg)
    elif mode=="coupled_fsi":
        from fsi_workflow import run
        if meta["interface_state"]!="INTERFACE_REVIEW_REQUIRED": raise ValueError("Conforming interface unavailable")
        interface=json.loads((parent/"interface.json").read_text())
        if cfg.get("interface_face_pairs")!=interface["face_pairs"]: raise ValueError("Review exact interface")
        result=run(parent/"fluid",parent/"solid",out,cfg);name="fsi-experiment.json"
    else: raise ValueError("Unsupported mechanical mode")
    result["preparation_sha256"]=file_hash(prep);write(out/name,result)
    return result
