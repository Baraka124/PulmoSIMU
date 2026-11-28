"""Inverse experiment on verified anatomical network; observed values supplied explicitly."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from computational_assets import checked_file,file_hash
from anatomical_flow_workflow import boundary_map
from inverse_network_physiology import fit

def run(parent,output,config):
    root=Path(parent).resolve(strict=True);out=Path(output).resolve()
    if out.exists() or root==out or root in out.parents:raise ValueError("Separate new output required")
    required={"times_s","pressure_waveforms_Pa","compliances_m3_Pa","initial_pressures_Pa",
              "quadratic_losses_Pa_s2_m6","injection_waveforms_m3_s","parameters","observations",
              "measurement_source","operator_measurements_and_parameters_attested","max_evaluations"}
    if not isinstance(config,dict) or set(config)!=required or config["operator_measurements_and_parameters_attested"] is not True:
        raise ValueError("Explicit inverse experiment and measurement attestation required")
    source=config["measurement_source"]
    if not isinstance(source,str) or not source.strip() or len(source)>256:raise ValueError("Explicit observation provenance required")
    index=checked_file(root,"flow-experiment.json")
    if index.stat().st_size>262144:raise ValueError("Oversized parent manifest")
    ih=file_hash(index);meta=json.loads(index.read_text())
    if meta.get("schema")!="pulmo.anatomical-flow-experiment/1" or meta.get("structure")!="airway_lumen":
        raise ValueError("Source-linked anatomical flow experiment required")
    p=checked_file(root,"network.json");info=meta["assets"]["network.json"]
    if p.stat().st_size!=info["bytes"] or p.stat().st_size>20_000_000 or file_hash(p)!=info["sha256"]:
        raise ValueError("Network integrity mismatch")
    network=json.loads(p.read_text())
    if len(network["edges"])!=meta["selected_branch_count"] or sorted(e["id"] for e in network["edges"])!=network["selected_branch_ids"]:
        raise ValueError("Network selection mismatch")
    def wave_map(mapping):
        if not isinstance(mapping,dict):raise ValueError("Waveform map required")
        keys=boundary_map({k:0 for k in mapping})
        return {k:mapping[str(k)] for k in keys}
    result,quality=fit(network["edges"],config["times_s"],wave_map(config["pressure_waveforms_Pa"]),
        boundary_map(config["compliances_m3_Pa"]),boundary_map(config["initial_pressures_Pa"]),
        quadratic_losses=boundary_map(config["quadratic_losses_Pa_s2_m6"]),
        injection_waveforms=wave_map(config["injection_waveforms_m3_s"]),parameters=config["parameters"],
        observations=config["observations"],max_evaluations=config["max_evaluations"])
    if file_hash(index)!=ih or file_hash(p)!=info["sha256"]:raise ValueError("Parent changed during inverse experiment")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".inverse-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        (stage/"experiment.json").write_text(json.dumps(config,indent=2,allow_nan=False))
        (stage/"fit-report.json").write_text(json.dumps(quality,indent=2,allow_nan=False))
        np.savez_compressed(stage/"fitted-fields.npz",**result)
        manifest={"schema":"pulmo.inverse-physiology-experiment/1","parent_manifest_sha256":ih,"network_sha256":info["sha256"],
          "ct_sha256":meta["ct_sha256"],"mask_sha256":meta["mask_sha256"],"source_files_rehashed":False,
          "measurement_source":source,"measurement_provenance_basis":"operator attestation; original instrument records not independently verified",
          "identifiability_review_required":quality["identifiability_review_required"],"fit_weighted_RMSE":quality["fit_weighted_RMSE"],
          "holdout_weighted_RMSE":quality["holdout_weighted_RMSE"],
          "assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir()},
          "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"inverse-experiment.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if out.exists():raise ValueError("Output appeared during experiment")
        stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent");p.add_argument("config_json");p.add_argument("output")
    a=p.parse_args()
    print(json.dumps(run(a.parent,a.output,json.loads(Path(a.config_json).read_text())),indent=2))
