"""Allowlisted pulmonary computational workflow operations.
All candidate-derived downstream anatomy/physics needs explicit stage approval.
Local execution only; no automatic publication or cloud worker claim.
"""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import platform
import tempfile
from computational_assets import file_hash
from computational_pipeline import execute,digest

def operation(module,fn,inputs,*,approval=True,kwargs=False):
    def run(i,out,p):
        f=getattr(importlib.import_module(module),fn)
        args=[i[k] for k in inputs]
        if kwargs:return f(*args,out,**p)
        return f(*args,out,p)
    return {"inputs":inputs,"approval":approval,"run":run}

def intake(i,out,p):
    from imaging_intake import normalize
    if set(p)!={"study_id","modality","quantity"}:raise ValueError("Explicit intake specification required")
    return normalize(i["image"],out,p["study_id"],modality=p["modality"],quantity=p["quantity"])

def candidates(i,out,p):
    from pulmonary_case_runner import run
    if set(p)!={"requests","geometry"} or type(p["geometry"]) is not bool:raise ValueError("Explicit candidate protocol required")
    with tempfile.TemporaryDirectory(prefix=".features-",dir=out.parent) as tmp:
        return run(i["intake"],out,Path(tmp)/"cache",p["requests"],geometry=p["geometry"])

OPERATIONS={
    "intake":{"inputs":["image"],"approval":False,"run":intake},
    "candidate_case":{"inputs":["intake"],"approval":False,"run":candidates},
    "branch_geometry":operation("branch_geometry_workflow","run",["ct","mask"],kwargs=True),
    "differential_geometry":operation("differential_geometry_workflow","run",["ct","mask","branches"],kwargs=True),
    "numerical_domain":operation("numerical_domain_workflow","run",["ct","mask"],kwargs=True),
    "steady_network":operation("anatomical_flow_workflow","run",["branches"]),
    "transient_network":operation("transient_flow_workflow","run",["network"]),
    "steady_fluid":operation("stokes_workflow","run",["domain"]),
    "transient_fluid":operation("transient_fem_workflow","run",["domain"]),
    "linear_solid":operation("linear_solid_workflow","run",["domain"]),
    "hyperelastic_solid":operation("hyperelastic_solid_workflow","run",["domain"]),
    "haemodynamics":operation("pulmonary_haemodynamics_workflow","run",["branches"]),
    "fsi":operation("fsi_workflow","run",["fluid_domain","solid_domain"]),
    "inverse_network":operation("inverse_physiology_workflow","run",["network"]),
    "instrument":operation("instrument_mechanics_workflow","run",["geometry"]),
    "physical_digital":operation("experimental_measurement_workflow","run",["recording","model"])
}

def revision():
    root=Path(__file__).resolve().parent
    # Conservative invalidation when any local engine/test file or installed
    # distribution version changes. Not a cryptographic environment attestation.
    files={p.name:file_hash(p) for p in sorted(root.glob("*.py"))}
    dependencies=sorted((d.metadata.get("Name",""),d.version) for d in importlib.metadata.distributions())
    return digest({"modules":files,"distributions":dependencies,"python":platform.python_version(),
                   "system":platform.system(),"machine":platform.machine()})

def run(plan,source_root,workspace,*,approvals=None):
    return execute(plan,source_root,workspace,OPERATIONS,engine_revision=revision(),approvals=approvals)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan_json");p.add_argument("source_root");p.add_argument("workspace");p.add_argument("--approvals-json")
    a=p.parse_args()
    report=run(json.loads(Path(a.plan_json).read_text()),a.source_root,a.workspace,
               approvals=json.loads(Path(a.approvals_json).read_text()) if a.approvals_json else None)
    print(json.dumps(report,indent=2,allow_nan=False))
    if not report["all_completed"]:raise SystemExit(2 if any(v["state"]=="FAILED" for v in report["stages"].values()) else 3)
