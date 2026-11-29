"""Offline pulmonary vascular experiments derived from branch morphometry."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from computational_assets import checked_file,file_hash
from anatomical_flow_network import build
from pulmonary_haemodynamics import run as simulate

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
    required={"selected_branch_ids","viscosity_Pa_s","density_kg_m3","max_gap_mm","times_s","inlet_node",
              "pressure_waveform_Pa","flow_waveform_m3_s","outlets","quadratic_losses_Pa_s2_m6","operator_parameters_attested"}
    if not isinstance(config,dict) or set(config)!=required or config["operator_parameters_attested"] is not True:
        raise ValueError("Explicit vascular experiment and parameter attestation required")
    index=checked_file(root,"branch-analysis.json")
    if index.stat().st_size>262144:raise ValueError("Oversized branch index")
    hashes={index:file_hash(index)}
    meta=json.loads(index.read_text())
    if meta.get("schema")!="pulmo.branch-analysis/1" or meta.get("structure") not in ("pulmonary_artery","pulmonary_vein","vascular_candidate"):
        raise ValueError("Source-linked pulmonary vascular branch analysis required")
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
    raw=config["outlets"]
    if not isinstance(raw,dict):raise ValueError("Outlet map required")
    outlets={k:raw[str(k)] for k in boundary_map({k:0 for k in raw})}
    arrays,quality=simulate(network,config["times_s"],inlet_node=config["inlet_node"],
        pressure_waveform_Pa=config["pressure_waveform_Pa"],flow_waveform_m3_s=config["flow_waveform_m3_s"],
        outlets=outlets,quadratic_losses=boundary_map(config["quadratic_losses_Pa_s2_m6"]))
    if any(file_hash(p)!=h for p,h in hashes.items()):raise ValueError("Input changed during experiment")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".haemodynamics-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        (stage/"experiment.json").write_text(json.dumps(config,indent=2,allow_nan=False))
        (stage/"vascular-network.json").write_text(json.dumps(network,indent=2,allow_nan=False))
        np.savez_compressed(stage/"haemodynamic-fields.npz",**arrays)
        manifest={"schema":"pulmo.haemodynamic-experiment/1","structure":meta["structure"],
            "ct_sha256":meta["ct_sha256"],"mask_sha256":meta["mask_sha256"],
            "branch_manifest_sha256":hashes[index],"branch_graph_sha256":meta["assets"]["branch-graph.json"]["sha256"],
            "branch_morphometry_sha256":meta["assets"]["branch-morphometry.json"]["sha256"],
            "source_files_rehashed":False,"selected_branch_count":len(network["edges"]),
            "quality":quality,"assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir()},
            "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"haemodynamic-experiment.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if out.exists():raise ValueError("Output appeared during experiment")
        stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("branch_package");p.add_argument("config_json");p.add_argument("output")
    a=p.parse_args()
    print(json.dumps(run(a.branch_package,a.output,json.loads(Path(a.config_json).read_text())),indent=2))
