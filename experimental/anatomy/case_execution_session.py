"""Local, single-writer execution session. No implicit approval or cloud dispatch.

One verified case archive -> preparation -> gated geometry -> repeatable
experiments. All intermediate paths are owned by the session.
"""
import argparse
import copy
from contextlib import contextmanager
import json
from pathlib import Path
import re
import tempfile
from browser_case_intake import require,read_json
from computational_assets import checked_file,file_hash
from computational_pipeline import atomic_json,digest,inventory
import pulmo_automation as automation
from case_domain_preparation import prepare as domain_prepare
from case_vascular_preparation import prepare as vascular_prepare
from case_fsi_preparation import prepare as fsi_prepare
from case_airway_experiment import run as airway_run
from case_physiology_experiment import run as physiology_run
from case_fsi_experiment import run as fsi_run
from case_numerical_study import sensitivity,convergence

MODES={"airway":("airflow","convergence"),"vascular":("haemodynamics",),"solid":("linear","hyperelastic"),"coupled":("fsi","sensitivity")}
ID=re.compile(r"[a-z][a-z0-9_-]{0,63}")

@contextmanager
def lock(root):
    p=root/".session-lock"
    try:p.mkdir()
    except FileExistsError as e:raise ValueError("Session already locked; inspect interrupted writer") from e
    try:yield
    finally:p.rmdir()

def initialize(archive,workspace,request,*,tissue=None):
    out=Path(workspace).resolve();archive=Path(archive).resolve(strict=True)
    require(not out.exists(),"Choose a new session directory")
    require(isinstance(request,dict) and set(request)=={"protocol","preparation"} and request["protocol"] in MODES and isinstance(request["preparation"],dict),"Explicit preparation protocol required")
    protocol=request["protocol"];p=dict(request["preparation"])
    require((protocol=="coupled")== (tissue is not None),"Reviewed tissue mask is required only for coupled protocol")
    require("selection" not in p,"Selection is determined by the selected protocol")
    archive_hash=file_hash(archive)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".case-session-",dir=out.parent) as tmp:
        stage=Path(tmp)/"session";stage.mkdir();prepared=stage/"prepared"
        if protocol=="coupled":rec=fsi_prepare(archive,tissue,prepared,**p)
        elif protocol=="vascular":rec=vascular_prepare(archive,prepared,**p)
        elif protocol=="airway":rec=domain_prepare(archive,prepared,selection="airway_lumen",**p)
        else:
            require(p.get("mesh","volume")=="volume","Solid protocol requires volumetric mesh")
            p["mesh"]="volume";rec=domain_prepare(archive,prepared,selection="lung",**p)
        require(file_hash(archive)==archive_hash,"Source archive changed")
        meta={"schema":"pulmo.case-execution-session/1","protocol":protocol,"request":request,
              "source_sha256":rec["source_sha256"],"registry_sha256":rec["registry_sha256"],"archive_sha256":archive_hash,
              "engine_revision":automation.revision(),"preparation_state":rec["state"],"prepared_assets":inventory(prepared),
              "review":"PENDING","clinical_navigation_allowed":False}
        atomic_json(stage/"session.json",meta);(stage/"experiments").mkdir()
        require(not out.exists(),"Output appeared");stage.rename(out)
    with lock(out):return publish(out)

def verify(root):
    root=Path(root).resolve(strict=True);meta=read_json(checked_file(root,"session.json"))
    require(meta.get("schema")=="pulmo.case-execution-session/1" and meta.get("protocol") in MODES and meta.get("clinical_navigation_allowed") is False,"Invalid case session")
    require(meta["engine_revision"]==automation.revision(),"Engine revision changed; create a new session")
    require(inventory(root/"prepared")==meta["prepared_assets"],"Prepared asset integrity mismatch")
    return root,meta

def ready_geometry(root,meta):
    marker=root/"geometry-receipt.json"
    if meta["protocol"]=="coupled":
        return {"kind":"paired-interface","assets":meta["prepared_assets"],"receipt_sha256":meta["prepared_assets"]["fsi-preparation.json"]["sha256"]}
    if not marker.exists():return None
    r=read_json(checked_file(root,"geometry-receipt.json"))
    require(r.get("schema")=="pulmo.session-geometry/1" and r["session_sha256"]==file_hash(root/"session.json") and inventory(root/"geometry")==r["assets"],"Geometry receipt or asset integrity mismatch")
    return r

def available(root,meta):
    modes=list(MODES[meta["protocol"]])
    if meta["protocol"]=="airway":
        r=read_json(checked_file(root/"prepared","domain-preparation.json"))
        if r.get("mesh_request")!="volume" or len(r.get("refinement_factors",[]))<2:modes.remove("convergence")
    return modes

def bind(params,required):
    p=copy.deepcopy(params)
    for k,v in required.items():
        require(k not in p or p[k]==v,"Explicit parameter conflicts with reviewed asset: "+k)
        p[k]=v
    return p

def status(workspace):
    root,meta=verify(workspace);g=ready_geometry(root,meta)
    jobs=[]
    for folder in sorted((root/"experiments").iterdir()):
        require(folder.is_dir() and not folder.is_symlink() and ID.fullmatch(folder.name),"Invalid experiment entry")
        r=read_json(checked_file(folder,"receipt.json"))
        require(r["session_sha256"]==file_hash(root/"session.json") and inventory(folder/"package")==r["assets"],"Experiment receipt or asset integrity mismatch")
        jobs.append({"id":folder.name,"mode":r["mode"],"state":"COMPLETED","execution_key":r["execution_key"],"receipt_sha256":file_hash(folder/"receipt.json"),"view_available":"case-physiology-view.json" in r["assets"]})
    pending=None
    if g is None and (root/"geometry/report.json").is_file():
        pending=read_json(checked_file(root,"geometry/report.json"))["stages"]
    state="GEOMETRY_READY_FOR_REVIEW" if g else "PREPARATION_REQUIRED" if meta["preparation_state"]!="PLAN_PREPARED_APPROVAL_REQUIRED" else "GEOMETRY_APPROVAL_REQUIRED"
    return {"schema":"pulmo.case-session-report/1","source_sha256":meta["source_sha256"],"registry_sha256":meta["registry_sha256"],
            "session_sha256":file_hash(root/"session.json"),"protocol":meta["protocol"],"state":state,
            "geometry_stages":pending,"available_modes":available(root,meta),"experiments":jobs,
            "solver_ready":False,"clinical_navigation_allowed":False}

def publish(root):
    report=status(root);atomic_json(root/"session-report.json",report);return report

def geometry(workspace,approvals=None):
    root,meta=verify(workspace)
    with lock(root):
        root,meta=verify(root)
        if ready_geometry(root,meta):return publish(root)
        require(meta["preparation_state"]=="PLAN_PREPARED_APPROVAL_REQUIRED","Preparation has not produced a usable domain")
        prep=root/"prepared";plan=read_json(checked_file(prep,"execution-plan.json"))
        report=automation.run(plan,prep/"source",root/"geometry",approvals=approvals)
        if report["all_completed"]:
            atomic_json(root/"geometry-receipt.json",{"schema":"pulmo.session-geometry/1","session_sha256":file_hash(root/"session.json"),"assets":inventory(root/"geometry")})
        return publish(root)

def experiment(workspace,experiment_id,request,approval=None):
    root,meta=verify(workspace)
    require(isinstance(experiment_id,str) and ID.fullmatch(experiment_id),"Invalid experiment ID")
    require(isinstance(request,dict) and set(request)=={"mode","parameters"} and request["mode"] in available(root,meta) and isinstance(request["parameters"],dict),"Experiment not supported by prepared protocol")
    with lock(root):
        root,meta=verify(root);g=ready_geometry(root,meta);require(g is not None,"Finish geometry preparation and review first")
        mode=request["mode"];p=request["parameters"];prep=root/"prepared";geo=root/"geometry/stages"
        key=digest({"session":file_hash(root/"session.json"),"geometry":digest(g),"id":experiment_id,"request":request,"engine_revision":meta["engine_revision"]})
        dest=root/"experiments"/experiment_id
        if dest.exists():
            r=read_json(checked_file(dest,"receipt.json"))
            require(approval==key and r["execution_key"]==key and inventory(dest/"package")==r["assets"],"Existing experiment identity mismatch")
            return publish(root)
        if approval!=key:return {"schema":"pulmo.case-experiment-request/1","state":"WAITING_APPROVAL","experiment_id":experiment_id,"mode":mode,"execution_key":key,"source_sha256":meta["source_sha256"],"clinical_navigation_allowed":False}
        with tempfile.TemporaryDirectory(prefix=".experiment-",dir=root) as tmp:
            stage=Path(tmp)/"stage";stage.mkdir();out=stage/"package"
            if mode=="airflow":
                branch=geo/"branches/package"
                airway_run(prep,branch,out,{"branch_manifest_sha256":file_hash(checked_file(branch,"branch-analysis.json")),"experiment":p})
            elif mode in ("haemodynamics","linear","hyperelastic"):
                branch=geo/("branches/package" if mode=="haemodynamics" else "domain/package")
                index="branch-analysis.json" if mode=="haemodynamics" else "domain.json"
                if mode in ("linear","hyperelastic"):
                    m=read_json(checked_file(branch,index));name=p.get("mesh_asset");require(name in m["assets"],"Explicit available mesh asset required")
                    p=bind(p,{"mesh_sha256":m["assets"][name]["sha256"]})
                physiology_run(prep,branch,out,{"mode":mode,"geometry_manifest_sha256":file_hash(checked_file(branch,index)),"experiment":p})
            elif mode=="convergence":
                branch=geo/"domain/package"
                require(set(p)=={"experiment","relative_tolerance","absolute_tolerance_m3_s"},"Explicit comparison settings required")
                convergence(prep,branch,out,{**p,"geometry_manifest_sha256":file_hash(checked_file(branch,"domain.json"))})
            else:
                r=read_json(checked_file(prep,"fsi-preparation.json"));base={"preparation_sha256":file_hash(prep/"fsi-preparation.json"),"interface_sha256":r["interface_sha256"]}
                interface=read_json(checked_file(prep,"interface.json"))
                actual={"interface_face_pairs":interface["face_pairs"],**{role+"_mesh_sha256":r["domains"][role]["mesh_sha256"] for role in ("fluid","solid")}}
                if mode=="fsi":fsi_run(prep,out,{**base,"experiment":bind(p,actual)})
                else:
                    require(set(p)=={"experiment","perturbations","operator_range_attested"},"Explicit sensitivity settings required")
                    sensitivity(prep,out,{"baseline":{**base,"experiment":bind(p["experiment"],actual)},"perturbations":p["perturbations"],"operator_range_attested":p["operator_range_attested"]})
            verify(root);require(ready_geometry(root,meta)==g,"Geometry changed during experiment")
            receipt={"schema":"pulmo.case-session-experiment/1","session_sha256":file_hash(root/"session.json"),"execution_key":key,"mode":mode,"request":request,"assets":inventory(out)}
            atomic_json(stage/"receipt.json",receipt);require(not dest.exists(),"Experiment appeared");stage.rename(dest)
        return publish(root)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    i=sub.add_parser("init");i.add_argument("archive");i.add_argument("workspace");i.add_argument("request_json");i.add_argument("--tissue")
    s=sub.add_parser("status");s.add_argument("workspace")
    g=sub.add_parser("geometry");g.add_argument("workspace");g.add_argument("--approvals-json")
    e=sub.add_parser("experiment");e.add_argument("workspace");e.add_argument("experiment_id");e.add_argument("request_json");e.add_argument("--approval")
    a=p.parse_args()
    if a.command=="init":r=initialize(a.archive,a.workspace,read_json(Path(a.request_json)),tissue=a.tissue)
    elif a.command=="status":r=status(a.workspace)
    elif a.command=="geometry":r=geometry(a.workspace,read_json(Path(a.approvals_json)) if a.approvals_json else None)
    else:r=experiment(a.workspace,a.experiment_id,read_json(Path(a.request_json)),a.approval)
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=="__main__":main()
