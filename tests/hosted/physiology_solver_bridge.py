"""Cross-language engineering acceptance: manufactured CSV to actual solver package.

No personal data, clinical calibration, CT segmentation or hosted job submission.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experimental/anatomy"))
from computational_assets import file_hash
from anatomical_flow_workflow import run as steady
from transient_flow_workflow import run as transient

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Original processed CPAP-format CSV; local only")
    parser.add_argument("--output", type=Path, help="New directory for original-recording benchmark evidence")
    args = parser.parse_args()
    if bool(args.csv) != bool(args.output):
        parser.error("--csv and --output must be used together")
    if args.csv:
        source = args.csv.resolve(strict=True)
        if not source.is_file() or source.stat().st_size>16000000:
            parser.error("Expected a bounded CSV file")
        out = args.output.resolve()
        if out.exists() or out==source or out in source.parents:
            parser.error("Output must be a separate new directory")
        # No writes to the original recording. Publish only successful local run.
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".pulmo-bridge-",dir=out.parent) as tmp:
            root=Path(tmp)/"benchmark";root.mkdir()
            execute(root,source)
            if out.exists():raise ValueError("Output appeared during benchmark")
            root.rename(out)
    else:
        with tempfile.TemporaryDirectory(prefix="pulmo-bridge-") as tmp:
            execute(Path(tmp),None)

def execute(root,source):
        tmp=str(root)
        js = ROOT / "tests/hosted/physiology-solver-bridge.cjs"
        extra=[str(source)] if source else []
        subprocess.run(["node", str(js), "prepare", tmp,*extra], check=True)
        b = json.loads((root / "boundary.json").read_text())
        config = json.loads((root / "draft.json").read_text())
        pkg = root / "branches"
        pkg.mkdir()
        # Explicit manufactured circular geometry and placeholder digests;
        # not a reconstructed CT or validated anatomical source.
        common = {"ct_sha256": "a"*64, "mask_sha256": "b"*64,
                  "structure": "airway_lumen", "shape": [3,3,20],
                  "voxel_to_ras_mm": np.eye(4).tolist()}
        graph = {"schema": "pulmo.anatomical-branch-graph/1",
                 "nodes_ras_mm": [[0,0,0],[0,0,10]],
                 "branches": [{"id":0,"start":0,"end":1,"length_mm":10,"closed":False}]}
        morph = {"schema":"pulmo.branch-morphometry/1",
                 "sections":[{"branch_id":0,"arc_mm":t,"area_mm2":np.pi*4,"status":"ESTIMATED"} for t in (2,5,8)]}
        assets = {}
        for name, obj in (("branch-graph.json",graph),("branch-morphometry.json",morph)):
            p = pkg / name
            p.write_text(json.dumps({**obj,**common}))
            assets[name] = {"bytes":p.stat().st_size,"sha256":file_hash(p)}
        (pkg / "branch-analysis.json").write_text(json.dumps({"schema":"pulmo.branch-analysis/1",**common,"assets":assets}))
        steady(pkg, root/"steady", {"selected_branch_ids":[0],"viscosity_Pa_s":1.8e-5,"density_kg_m3":1.2,"max_gap_mm":4,
             "pressures_Pa":{"0":1,"1":0},"injections_m3_s":{},"operator_selection_attested":True})
        # Verify incomplete UI draft cannot execute. Attest only fixture values.
        try:
            transient(root/"steady", root/"reject", config)
        except ValueError as exc:
            assert "attestation" in str(exc)
        else:
            raise AssertionError("Incomplete draft accepted")
        config["pressure_waveforms_Pa"] = {"1":[0.0]*len(config["times_s"])}
        config["operator_parameters_attested"] = True
        result = transient(root/"steady",root/"result",config)
        assert not result["clinical_navigation_allowed"]
        for name,info in result["assets"].items():
            f=root/"result"/name
            assert f.stat().st_size==info["bytes"] and file_hash(f)==info["sha256"]
        with np.load(root/"result"/"transient-fields.npz",allow_pickle=False) as z:
            np.testing.assert_allclose(z["flow_m3_s"][:,0],b["flow_m3_s"],atol=1e-12,rtol=0)
            integral=np.dot(np.diff(z["times_s"]),z["flow_m3_s"][1:,0])
            assert abs(integral-b["sourceNetVolumeM3"])<1e-12
        q=result["quality"]
        assert q["max_nodal_residual_m3_s"]<1e-12
        assert q["max_step_energy_residual_J"]<1e-10
        print("PASS actual steady and transient workflow; manifest assets, conservation and incomplete draft rejection",json.dumps(q),flush=True)
        subprocess.run(["node",str(js),"review",tmp,*extra],check=True)
        (root/"benchmark-classification.json").write_text(json.dumps({
            "classification":"ASSUMED_CIRCULAR_BRANCH_BENCHMARK_NOT_RECONSTRUCTED_ANATOMY",
            "source":"OPERATOR_SUPPLIED_RECORDING_UNVERIFIED" if source else "MANUFACTURED",
            "assumed_radius_mm":2.0,"assumed_length_mm":10.0,
            "viscosity_Pa_s":1.8e-5,"density_kg_m3":1.2,
            "reference_pressure_Pa":0.0,"injection_node":0,"edge_id":0,
            "compliance_included":False,"pressure_measurement_used":False,
            "independent_validation":False,"clinical_validated":False,
            "model_limitations":"Rigid linear resistance, imposed flow, no compliance or reconstructed anatomy; no patient association."
        },indent=2))

if __name__=="__main__":
    main()
