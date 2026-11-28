"""Offline experiment from a branch-analysis package; no inferred boundary conditions."""
import argparse
import json
from pathlib import Path
import tempfile
from computational_assets import checked_file,file_hash
from anatomical_flow_network import build,simulate

def boundary_map(data):
    if not isinstance(data,dict):raise ValueError("Boundary object required")
    result={}
    for key,value in data.items():
        if not isinstance(key,str) or len(key)>8 or not key.isascii() or not key.isdecimal() or str(int(key))!=key:
            raise ValueError("Use canonical nonnegative graph node IDs")
        if type(value) not in (int,float):raise ValueError("Numeric SI boundary value required")
        result[int(key)]=value
    return result

def run(branch_package,output,config):
    root=Path(branch_package).resolve(strict=True);out=Path(output).resolve()
    if out.exists() or root==out or root in out.parents:raise ValueError("Separate new output required")
    if not isinstance(config,dict) or set(config)!={"selected_branch_ids","viscosity_Pa_s","density_kg_m3","max_gap_mm","pressures_Pa","injections_m3_s","operator_selection_attested"} or config["operator_selection_attested"] is not True:
        raise ValueError("Explicit experiment configuration and operator selection attestation required")
    index=checked_file(root,"branch-analysis.json")
    if index.stat().st_size>262144:raise ValueError("Oversized branch index")
    hashes={index:file_hash(index)}
    meta=json.loads(index.read_text())
    if meta.get("schema")!="pulmo.branch-analysis/1" or meta.get("structure")!="airway_lumen":
        raise ValueError("Source-linked airway branch analysis required")
    objects=[]
    for name in ("branch-graph.json","branch-morphometry.json"):
        path=checked_file(root,name);info=meta["assets"][name]
        if path.stat().st_size!=info["bytes"] or path.stat().st_size>100_000_000 or file_hash(path)!=info["sha256"]:
            raise ValueError("Branch asset integrity mismatch")
        hashes[path]=info["sha256"]
        obj=json.loads(path.read_text())
        if any(obj[k]!=meta[k] for k in ("ct_sha256","mask_sha256","structure","shape","voxel_to_ras_mm")):
            raise ValueError("Branch asset lineage mismatch")
        objects.append(obj)
    network=build(*objects,config["selected_branch_ids"],viscosity_pa_s=config["viscosity_Pa_s"],
                  density_kg_m3=config["density_kg_m3"],max_gap_mm=config["max_gap_mm"])
    result=simulate(network,boundary_map(config["pressures_Pa"]),boundary_map(config["injections_m3_s"]))
    if any(file_hash(p)!=h for p,h in hashes.items()):raise ValueError("Input changed during experiment")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".network-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        for name,data in (("experiment.json",config),("network.json",network),("steady-flow.json",result)):
            (stage/name).write_text(json.dumps(data,indent=2,allow_nan=False))
        manifest={"schema":"pulmo.anatomical-flow-experiment/1","structure":"airway_lumen",
          "ct_sha256":meta["ct_sha256"],"mask_sha256":meta["mask_sha256"],
          "branch_manifest_sha256":hashes[index],"branch_graph_sha256":hashes[root/"branch-graph.json"],
          "branch_morphometry_sha256":hashes[root/"branch-morphometry.json"],
          "source_files_rehashed":False,"source_identity_basis":"verified branch package lineage; original CT and mask not supplied",
          "operator_selection_attested":True,"model":"steady rigid circular-equivalent branch network",
          "selected_branch_count":len(network["selected_branch_ids"]),"excluded_branch_count":len(network["excluded_branch_ids"]),
          "quality":result["quality"],"assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir()},
          "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"flow-experiment.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if out.exists():raise ValueError("Output appeared during experiment")
        stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("branch_package");p.add_argument("config_json");p.add_argument("output")
    a=p.parse_args()
    print(json.dumps(run(a.branch_package,a.output,json.loads(Path(a.config_json).read_text())),indent=2))
