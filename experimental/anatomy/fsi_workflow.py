"""Coupled experiment on disjoint aligned voxel-cell domains.
The operator must explicitly identify the solid as a relevant tissue region.
"""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from computational_assets import checked_file,file_hash
from quasistatic_fsi import solve

def run(fluid_package,solid_package,output,config):
    roots=[Path(p).resolve(strict=True) for p in (fluid_package,solid_package)]
    out=Path(output).resolve()
    if roots[0]==roots[1] or out.exists() or any(out==r or r in out.parents for r in roots):
        raise ValueError("Distinct domains and separate new output required")
    required={"fluid_mesh_sha256","solid_mesh_sha256","interface_face_pairs","patches","viscosity_Pa_s","density_kg_m3",
              "young_modulus_Pa","poisson_ratio","constraints","relaxation","tolerance_mm","max_iterations","operator_interface_and_material_attested"}
    if not isinstance(config,dict) or set(config)!=required or config["operator_interface_and_material_attested"] is not True:
        raise ValueError("Explicit coupled-domain configuration required")
    meshes=[];manifests=[];hashes={}
    for root,role in zip(roots,("fluid","solid")):
        p=checked_file(root,"domain.json")
        if p.stat().st_size>262144:raise ValueError("Oversized domain manifest")
        hashes[p]=file_hash(p);meta=json.loads(p.read_text())
        allowed=("airway_lumen","pulmonary_artery","pulmonary_vein") if role=="fluid" else ("lung","RUL","RML","RLL","LUL","LLL","airway_wall_candidate")
        if meta.get("schema")!="pulmo.numerical-domain/1" or meta.get("structure") not in allowed or meta.get("coordinate_units")!="mm":
            raise ValueError("Explicit compatible fluid and solid domain types required")
        q=meta["volume_quality"]
        if not q or q.get("candidate_domain_topology_ok") is not True or q.get("face_connected_components")!=1:raise ValueError("Audited manifold domain required")
        p=checked_file(root,"volume-mesh.npz");info=meta["assets"]["volume-mesh.npz"]
        if config[role+"_mesh_sha256"]!=info["sha256"] or p.stat().st_size!=info["bytes"] or p.stat().st_size>30_000_000 or file_hash(p)!=info["sha256"]:
            raise ValueError("Mesh identity mismatch")
        hashes[p]=info["sha256"]
        with np.load(p,allow_pickle=False) as z:
            mesh=(z["nodes_ras_mm"],z["tetrahedra"],z["boundary_triangles"])
        if [len(v) for v in mesh]!=[q["nodes"],q["tetrahedra"],q["boundary_faces"]]:raise ValueError("Mesh dimensions mismatch")
        meshes.append(mesh);manifests.append(meta)
    a,b=manifests
    if a["ct_sha256"]!=b["ct_sha256"] or a["mask_sha256"]==b["mask_sha256"] or a["shape"]!=b["shape"] or not np.allclose(a["voxel_to_ras_mm"],b["voxel_to_ras_mm"],atol=1e-7,rtol=0):
        raise ValueError("Distinct aligned masks of same CT required")
    # Base meshes are exact voxel-cell unions. Validate centroid cell counts
    # and volume against the declared grid, then reject overlapping occupied cells.
    affine=np.asarray(a["voxel_to_ras_mm"],dtype=float);inv=np.linalg.inv(affine);occupied=[]
    for (x,t,f),meta in zip(meshes,manifests):
        cell=x[t].mean(axis=1)@inv[:3,:3].T+inv[:3,3]
        ijk=np.floor(cell+.5).astype(int)
        unique,count=np.unique(ijk,axis=0,return_counts=True)
        if np.any(ijk<0) or np.any(ijk>=np.asarray(a["shape"])) or np.any(count!=6) or len(unique)!=meta["volume_quality"]["foreground_voxels"]:
            raise ValueError("Expected base voxel-cell mesh")
        vertex=x[t]@inv[:3,:3].T+inv[:3,3]
        if not np.all(np.abs(vertex-ijk[:,None,:])<=.500001) or not np.allclose(np.abs(vertex-ijk[:,None,:]),.5,atol=1e-6,rtol=0):
            raise ValueError("Mesh not aligned to base voxel corners")
        occupied.append({tuple(k) for k in unique})
    if occupied[0]&occupied[1]:raise ValueError("Fluid and solid voxel-cell interiors overlap")
    arrays,quality=solve(*meshes,config["interface_face_pairs"],**{k:config[k] for k in
        ("patches","viscosity_Pa_s","density_kg_m3","young_modulus_Pa","poisson_ratio","constraints","relaxation","tolerance_mm","max_iterations")})
    if any(file_hash(p)!=h for p,h in hashes.items()):raise ValueError("Input changed during coupling")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fsi-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        np.savez_compressed(stage/"coupled-fields.npz",**arrays)
        (stage/"experiment.json").write_text(json.dumps(config,indent=2,allow_nan=False))
        manifest={"schema":"pulmo.quasistatic-fsi/1","ct_sha256":a["ct_sha256"],
            "fluid_mask_sha256":a["mask_sha256"],"solid_mask_sha256":b["mask_sha256"],
            "fluid_domain_manifest_sha256":hashes[roots[0]/"domain.json"],"solid_domain_manifest_sha256":hashes[roots[1]/"domain.json"],
            "fluid_mesh_sha256":config["fluid_mesh_sha256"],"solid_mesh_sha256":config["solid_mesh_sha256"],
            "solid_interpretation":"operator-identified homogenized tissue region, not automatically reconstructed wall",
            "source_files_rehashed":False,"reference_voxel_overlap":0,"quality":quality,
            "assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir()},
            "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"fsi-experiment.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if out.exists():raise ValueError("Output appeared during coupling")
        stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fluid");p.add_argument("solid");p.add_argument("config_json");p.add_argument("output")
    a=p.parse_args()
    print(json.dumps(run(a.fluid,a.solid,a.output,json.loads(Path(a.config_json).read_text())),indent=2))
