"""Verified, local steady airway experiment on a prepared native crop.
The selected branch package must come from the actual crop and the operator
must explicitly identify the graph manifest and prescribe boundaries.
"""
import argparse
import json
from pathlib import Path
import tempfile
from computational_assets import checked_file,file_hash
from anatomical_flow_workflow import run as solve
from browser_case_intake import require

def run(prepared,branch_package,output,config):
    root=Path(prepared).resolve(strict=True);branches=Path(branch_package).resolve(strict=True);out=Path(output).resolve()
    require(not out.exists() and root!=out and branches!=out and root not in out.parents and branches not in out.parents,"Separate new experiment output required")
    require(isinstance(config,dict) and set(config)=={"branch_manifest_sha256","experiment"},"Explicit branch identity and experiment required")
    receipt_path=checked_file(root,"domain-preparation.json")
    receipt=json.loads(receipt_path.read_text())
    require(receipt.get("schema")=="pulmo.case-domain-preparation/1" and receipt.get("selection")=="airway_lumen" and receipt.get("state")=="PLAN_PREPARED_APPROVAL_REQUIRED" and receipt.get("resolution",{}).get("method")=="native exact crop","Native prepared airway case required")
    plan_path=checked_file(root,"execution-plan.json");plan=json.loads(plan_path.read_text())
    source=Path(root/"source")
    ct=checked_file(source,"domain-ct.nii");mask=checked_file(source,"domain-mask.nii")
    original=checked_file(source,"source.nii");registry=checked_file(source,"integrated-case.json")
    index=checked_file(branches,"branch-analysis.json")
    tracked={p:file_hash(p) for p in (receipt_path,plan_path,ct,mask,original,registry,index)}
    require(tracked[original]==receipt["source_sha256"] and tracked[registry]==receipt["registry_sha256"],"Original case identity mismatch")
    require(tracked[ct]==plan["sources"]["ct"]["sha256"] and tracked[mask]==plan["sources"]["mask"]["sha256"],"Prepared crop identity mismatch")
    require(tracked[index]==config["branch_manifest_sha256"],"Reviewed branch identity mismatch")
    meta=json.loads(index.read_text())
    require(meta.get("schema")=="pulmo.branch-analysis/1" and meta.get("structure")=="airway_lumen" and meta.get("ct_sha256")==tracked[ct] and meta.get("mask_sha256")==tracked[mask],"Branch source identity mismatch")
    for name in ("branch-graph.json","branch-morphometry.json"):
        p=checked_file(branches,name);tracked[p]=file_hash(p)
        require(tracked[p]==meta["assets"][name]["sha256"],"Branch asset identity mismatch")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".case-airflow-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package"
        flow=solve(branches,stage,config["experiment"])
        require(all(file_hash(p)==h for p,h in tracked.items()),"Experiment input changed")
        handoff={"schema":"pulmo.case-airway-experiment/1","source_sha256":tracked[original],"registry_sha256":tracked[registry],
                 "domain_preparation_sha256":tracked[receipt_path],"execution_plan_sha256":tracked[plan_path],
                 "native_crop_ct_sha256":tracked[ct],"native_crop_mask_sha256":tracked[mask],
                 "branch_manifest_sha256":tracked[index],"flow_manifest_sha256":file_hash(stage/"flow-experiment.json"),
                 "native_crop_bounds":receipt["native_crop_bounds"],"quality":flow["quality"],"review":"PENDING","clinical_navigation_allowed":False}
        (stage/"case-airflow.json").write_text(json.dumps(handoff,indent=2,allow_nan=False))
        require(not out.exists(),"Output appeared during execution");stage.rename(out)
    return handoff

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prepared","branch_package","output","config_json"):p.add_argument(name)
    a=p.parse_args()
    print(json.dumps(run(a.prepared,a.branch_package,a.output,json.loads(Path(a.config_json).read_text())),indent=2,allow_nan=False))
