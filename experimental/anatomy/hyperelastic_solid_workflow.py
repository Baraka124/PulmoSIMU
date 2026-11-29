"""Local finite-strain hyperelastic experiment on a lung/lobar regional domain.
The supplied mask is a homogenized solid region, not resolved tissue microstructure.
"""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from computational_assets import checked_file,file_hash
from hyperelastic_solid_fem import solve

def run(parent,output,config):
    root=Path(parent).resolve(strict=True);out=Path(output).resolve()
    if out.exists() or root==out or root in out.parents:raise ValueError("Separate new output required")
    required={"mesh_asset","mesh_sha256","young_modulus_Pa","poisson_ratio","constraints","tractions","body_force_N_m3","operator_material_and_boundary_attested","load_steps"}
    if not isinstance(config,dict) or set(config)!=required or config["operator_material_and_boundary_attested"] is not True:
        raise ValueError("Explicit solid region material, constraints and loads required")
    index=checked_file(root,"domain.json")
    if index.stat().st_size>262144:raise ValueError("Domain manifest too large")
    ih=file_hash(index);meta=json.loads(index.read_text())
    if meta.get("schema")!="pulmo.numerical-domain/1" or meta.get("structure") not in ("lung","RUL","RML","RLL","LUL","LLL","airway_wall_candidate") or meta.get("coordinate_units")!="mm":
        raise ValueError("Explicit lung tissue-region domain required")
    name=config["mesh_asset"]
    if name not in ("volume-mesh.npz","volume-mesh-refinement-2.npz","volume-mesh-refinement-4.npz"):
        raise ValueError("Unsupported volume mesh")
    q=meta["volume_quality"] if name=="volume-mesh.npz" else next((v["quality"] for v in meta.get("refinement_family",[]) if v["asset"]==name),None)
    if not q or q.get("candidate_domain_topology_ok") is not True or q.get("face_connected_components")!=1:
        raise ValueError("Single audited manifold domain required")
    p=checked_file(root,name);info=meta["assets"][name]
    if config["mesh_sha256"]!=info["sha256"] or p.stat().st_size!=info["bytes"] or p.stat().st_size>30_000_000 or file_hash(p)!=info["sha256"]:
        raise ValueError("Mesh identity mismatch")
    with np.load(p,allow_pickle=False) as z:
        x=z["nodes_ras_mm"];t=z["tetrahedra"];f=z["boundary_triangles"]
    if len(x)!=q["nodes"] or len(t)!=q["tetrahedra"] or len(f)!=q["boundary_faces"]:
        raise ValueError("Mesh dimensions disagree with audit")
    arrays,quality=solve(x,t,f,young_modulus_Pa=config["young_modulus_Pa"],poisson_ratio=config["poisson_ratio"],
        constraints=config["constraints"],tractions=config["tractions"],body_force_N_m3=config["body_force_N_m3"],load_steps=config["load_steps"])
    if file_hash(index)!=ih or file_hash(p)!=info["sha256"]:raise ValueError("Domain changed during experiment")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hyperelastic-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        np.savez_compressed(stage/"hyperelastic-fields.npz",nodes_RAS_mm=x,tetrahedra=t,boundary_triangles=f,**arrays)
        (stage/"experiment.json").write_text(json.dumps(config,indent=2,allow_nan=False))
        manifest={"schema":"pulmo.hyperelastic-solid-experiment/1","domain_manifest_sha256":ih,"mesh_sha256":info["sha256"],
          "ct_sha256":meta["ct_sha256"],"mask_sha256":meta["mask_sha256"],"structure":meta["structure"],
          "source_files_rehashed":False,"model":quality["model"],
          "region_interpretation":"operator-reviewed candidate solid region; no inferred constitutive properties or verified tissue microstructure",
          "quality":quality,"assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir()},
          "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"hyperelastic-experiment.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if out.exists():raise ValueError("Output appeared during execution")
        stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain");p.add_argument("config_json");p.add_argument("output")
    a=p.parse_args()
    print(json.dumps(run(a.domain,a.output,json.loads(Path(a.config_json).read_text())),indent=2))
