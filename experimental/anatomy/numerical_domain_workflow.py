"""Offline numerical geometry package from explicitly aligned CT and binary masks."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import nibabel as nib
from computational_assets import file_hash
from segmentation_pipeline import KINDS
from surface_topology import reconstruct
from tetrahedral_domain import build,MAX_GRID
from mesh_refinement import family

def run(ct,mask,output,*,structure,volume_mesh=True,refinement_factors=None):
    if structure not in KINDS or type(volume_mesh) is not bool:raise ValueError("Explicit structure and mesh selection required")
    ct,mask=[Path(p).resolve(strict=True) for p in (ct,mask)]
    out=Path(output).resolve()
    if out.exists():raise ValueError("Choose new output")
    before=[file_hash(p) for p in (ct,mask)]
    ci,mi=nib.load(str(ct)),nib.load(str(mask))
    if len(ci.shape)!=3 or ci.shape!=mi.shape or np.prod(ci.shape)>MAX_GRID or min(ci.shape)<3:
        raise ValueError("Matching bounded 3D grids required")
    a,ac=ci.get_sform(coded=True);b,bc=mi.get_sform(coded=True)
    if not ac or not bc or not np.allclose(a,b,rtol=0,atol=1e-4):
        raise ValueError("Source and mask affine mismatch")
    for im in (ci,mi):
        q,qc=im.get_qform(coded=True);s,_=im.get_sform(coded=True)
        if im.header.get_xyzt_units()[0]!="mm" or (qc and not np.allclose(q,s,rtol=0,atol=1e-4)):
            raise ValueError("Unambiguous mm frame required")
    spacing=np.linalg.norm(a[:3,:3],axis=0)
    if np.any(spacing<.1) or np.any(spacing>10) or not np.allclose((a[:3,:3]/spacing).T@(a[:3,:3]/spacing),np.eye(3),rtol=0,atol=1e-5):
        raise ValueError("Orthogonal supported mm grid required")
    m=np.asarray(mi.dataobj)
    vertices,triangles,surface=reconstruct(m,a)
    if refinement_factors is not None and not volume_mesh:raise ValueError("Refinement requires volume mesh")
    levels=family(m,a,factors=refinement_factors) if refinement_factors is not None else None
    volume=(levels[0]["nodes"],levels[0]["tetrahedra"],levels[0]["boundary"],levels[0]["element_quality"],levels[0]["quality"]) if levels else (build(m,a) if volume_mesh else None)
    if before!=[file_hash(p) for p in (ct,mask)]:raise ValueError("Source changed during meshing")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".domain-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        np.savez_compressed(stage/"surface.npz",vertices_ras_mm=vertices,triangles=triangles)
        (stage/"surface-quality.json").write_text(json.dumps(surface,indent=2,allow_nan=False))
        vreport=None
        if volume is not None:
            nodes,tets,boundary,quality,vreport=volume
            np.savez_compressed(stage/"volume-mesh.npz",nodes_ras_mm=nodes,tetrahedra=tets,boundary_triangles=boundary,element_mean_ratio=quality)
            (stage/"volume-quality.json").write_text(json.dumps(vreport,indent=2,allow_nan=False))
        refinement=[]
        for level in levels or []:
            factor=level["factor"];name="volume-mesh.npz" if factor==1 else f"volume-mesh-refinement-{factor}.npz"
            if factor!=1:
                np.savez_compressed(stage/name,nodes_ras_mm=level["nodes"],tetrahedra=level["tetrahedra"],boundary_triangles=level["boundary"],element_mean_ratio=level["element_quality"])
            refinement.append({"asset":name,**{k:level[k] for k in ("factor","spacing_mm","maximum_element_edge_mm","voxel_to_ras_mm","quality")}})
        manifest={"schema":"pulmo.numerical-domain/1","ct_sha256":before[0],"mask_sha256":before[1],"structure":structure,
           "shape":list(ci.shape),"voxel_to_ras_mm":a.tolist(),"coordinate_units":"mm",
           "surface_quality":surface,"volume_quality":vreport,"refinement_family":refinement,"boundary_conditions_assigned":False,
           "mesh_domains_equivalent":False,"domain_difference":"marching-cubes iso-surface vs exact voxel-cell union; not interchangeable boundaries",
           "solver_ready":False,"clinical_navigation_allowed":False,"review":"PENDING",
           "assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir()}}
        (stage/"domain.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if out.exists():raise ValueError("Output appeared during execution")
        stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ct","mask","output"):p.add_argument(name)
    p.add_argument("--structure",required=True,choices=KINDS);p.add_argument("--surface-only",action="store_true")
    p.add_argument("--refinement-factors",nargs="+",type=int)
    a=p.parse_args()
    print(json.dumps(run(a.ct,a.mask,a.output,structure=a.structure,volume_mesh=not a.surface_only,refinement_factors=a.refinement_factors),indent=2))
