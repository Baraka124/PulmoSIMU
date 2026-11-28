"""Mesh resolution comparison on an unchanged voxel-cell domain.
No automatic certification of convergence from two or three levels.
"""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from computational_assets import checked_file,file_hash
from stokes_workflow import run as run_stokes

def planar_patches(nodes,faces,specs):
    x=np.asarray(nodes,dtype=float);f=np.asarray(faces)
    if not isinstance(specs,list) or not 2<=len(specs)<=32:raise ValueError("Explicit planar patches required")
    result=[];geometry=[]
    for s in specs:
        if not isinstance(s,dict) or set(s)!={"name","role","point_RAS_mm","outward_normal_RAS","pressure_Pa"}:raise ValueError("Explicit oriented physical plane required")
        p=np.asarray(s["point_RAS_mm"],dtype=float);n=np.asarray(s["outward_normal_RAS"],dtype=float)
        if p.shape!=(3,) or n.shape!=(3,) or not np.isfinite(p).all() or not np.isfinite(n).all() or abs(np.linalg.norm(n)-1)>1e-6:
            raise ValueError("Finite unit physical normal required")
        tri=x[f];av=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])/2
        area=np.linalg.norm(av,axis=1)
        if np.any(area<=0):raise ValueError("Degenerate boundary")
        on=np.all(np.abs((tri-p)@n)<1e-5,axis=1)&((av@n)/area>1-1e-6)
        ids=np.flatnonzero(on)
        if not len(ids):raise ValueError("No matching exterior plane faces")
        result.append({"name":s["name"],"role":s["role"],"pressure_Pa":s["pressure_Pa"],"face_ids":ids.tolist()})
        geometry.append({"name":s["name"],"area_mm2":float(area[ids].sum()),
          "centroid_RAS_mm":np.average(tri[ids].mean(axis=1),axis=0,weights=area[ids]).tolist()})
    return result,geometry

def run(parent,output,config):
    root=Path(parent).resolve(strict=True);out=Path(output).resolve()
    if out.exists() or out==root or root in out.parents:raise ValueError("Separate new output required")
    if not isinstance(config,dict) or set(config)!={"planes","viscosity_Pa_s","density_kg_m3","operator_boundary_attested"} or config["operator_boundary_attested"] is not True:
        raise ValueError("Explicit physical experiment required")
    index=checked_file(root,"domain.json")
    if index.stat().st_size>262144:raise ValueError("Oversized domain index")
    ih=file_hash(index);meta=json.loads(index.read_text())
    if meta.get("schema")!="pulmo.numerical-domain/1":raise ValueError("Numerical domain required")
    levels=meta.get("refinement_family",[])
    if not 2<=len(levels)<=3 or [v["factor"] for v in levels] not in ([1,2],[1,4],[1,2,4]):
        raise ValueError("At least two nested mesh resolutions required")
    baseline=None;rows=[];source_hashes={}
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".convergence-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        for level in levels:
            name=level["asset"];factor=level["factor"]
            if name!=("volume-mesh.npz" if factor==1 else f"volume-mesh-refinement-{factor}.npz"):
                raise ValueError("Invalid refinement asset identity")
            p=checked_file(root,name);info=meta["assets"][name]
            if p.stat().st_size!=info["bytes"] or p.stat().st_size>30_000_000 or file_hash(p)!=info["sha256"]:
                raise ValueError("Mesh integrity mismatch")
            source_hashes[p]=info["sha256"]
            with np.load(p,allow_pickle=False) as z:
                x=z["nodes_ras_mm"];f=z["boundary_triangles"];t=z["tetrahedra"]
            if len(t)>12000:raise ValueError("Refined mesh exceeds Stokes budget")
            patches,geom=planar_patches(x,f,config["planes"])
            signature=np.array([[v["area_mm2"],*v["centroid_RAS_mm"]] for v in geom])
            if baseline is None:baseline=signature
            elif not np.allclose(signature,baseline,rtol=1e-8,atol=1e-6):
                raise ValueError("Physical patch area or centroid changed across levels")
            cfg={"mesh_asset":name,"mesh_sha256":info["sha256"],"patches":patches,
                "viscosity_Pa_s":config["viscosity_Pa_s"],"density_kg_m3":config["density_kg_m3"],"operator_boundary_attested":True}
            folder=stage/f"level-{factor}";m=run_stokes(root,folder,cfg);q=m["quality"]
            rows.append({"factor":factor,"maximum_element_edge_mm":level["maximum_element_edge_mm"],
                "tetrahedra":len(t),"patch_geometry":geom,"patch_fluxes_m3_s":{v["name"]:v["outward_flux_m3_s"] for v in q["patches"]},
                "wall_shear_mean_Pa":q["surface_stress"]["area_weighted_face_mean_shear_magnitude_Pa"],
                "viscous_dissipation_W":q["viscous_dissipation_W"],"divergence_rms_per_s":q["divergence_rms_per_s"],
                "global_flux_residual_m3_s":q["global_outward_flux_residual_m3_s"],
                "experiment_manifest_sha256":file_hash(folder/"stokes-experiment.json")})
        changes=[]
        for prev,cur in zip(rows,rows[1:]):
            def delta(a,b):return {"absolute_change":float(abs(b-a)),"relative_to_finer":float(abs(b-a)/abs(b)) if abs(b)>1e-20 else None}
            changes.append({"from_factor":prev["factor"],"to_factor":cur["factor"],
              "patch_flux_changes":{k:delta(v,cur["patch_fluxes_m3_s"][k]) for k,v in prev["patch_fluxes_m3_s"].items()},
              "dissipation_change":delta(prev["viscous_dissipation_W"],cur["viscous_dissipation_W"]),
              "wall_shear_change":delta(prev["wall_shear_mean_Pa"],cur["wall_shear_mean_Pa"])})
        if file_hash(index)!=ih or any(file_hash(p)!=h for p,h in source_hashes.items()):raise ValueError("Source changed during study")
        manifest={"schema":"pulmo.stokes-refinement-study/1","domain_manifest_sha256":ih,
          "configuration":config,"levels":rows,"successive_changes":changes,"convergence_certified":False,
          "limitations":["Matched full planar face selections by physical geometry; not arbitrary anatomical patches",
             "Area and centroid comparisons are consistency checks, not proof of identical boundary shape",
             "No analytical solution comparison or asymptotic convergence order established",
             "Fixed staircase anatomy; refinement reduces discretisation scale, not image error"],
          "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"convergence.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if out.exists():raise ValueError("Output appeared during study")
        stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain");p.add_argument("config_json");p.add_argument("output")
    a=p.parse_args()
    print(json.dumps(run(a.domain,a.output,json.loads(Path(a.config_json).read_text())),indent=2))
