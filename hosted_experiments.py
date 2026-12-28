"""AUT-C08/C09: owner-scoped research experiments and verified derived assets."""
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import re
import shutil
import subprocess
import sys
from uuid import UUID
from fastapi import HTTPException
import hosted_cases as cases
import hosted_anatomy_runner as anatomy

ENGINE=Path(__file__).resolve().with_name("hosted_physiology.py")
MODES={"steady_airway":("branches","branch-analysis.json","flow-experiment.json","pulmo.anatomical-flow-experiment/1","branch_manifest_sha256"),
       "transient_airway":("","flow-experiment.json","transient-experiment.json","pulmo.transient-flow-experiment/1","parent_manifest_sha256"),
       "fluid_fem":("domain","domain.json","stokes-experiment.json","pulmo.stokes-experiment/1","domain_manifest_sha256")}
MODES.update({"transient_fem":("domain","domain.json","transient-fem-experiment.json","pulmo.transient-fem-experiment/1","domain_manifest_sha256"),
    "arterial_haemodynamics":("regions/artery/branches","branch-analysis.json","haemodynamic-experiment.json","pulmo.haemodynamic-experiment/1","branch_manifest_sha256"),
    "venous_haemodynamics":("regions/vein/branches","branch-analysis.json","haemodynamic-experiment.json","pulmo.haemodynamic-experiment/1","branch_manifest_sha256")})
MODES.update({"prepare_wall_domains":("","anatomy-receipt.json","coupled-preparation.json","pulmo.hosted-coupled-preparation/1","anatomy_receipt_sha256"),
    "linear_solid":("","coupled-preparation.json","elastic-experiment.json","pulmo.linear-solid-experiment/1","preparation_sha256"),
    "hyperelastic_solid":("","coupled-preparation.json","hyperelastic-experiment.json","pulmo.hyperelastic-solid-experiment/1","preparation_sha256"),
    "coupled_fsi":("","coupled-preparation.json","fsi-experiment.json","pulmo.quasistatic-fsi/1","preparation_sha256")})
MODES["fsi_sensitivity"]=("","coupled-preparation.json","sensitivity.json","pulmo.hosted-fsi-sensitivity/1","preparation_sha256")
MODES["cardiopulmonary"]=("","coupled-respiration-experiment.json","cardiopulmonary-experiment.json","pulmo.cardiopulmonary-experiment/1","parent_manifest_sha256")
MODES["coupled_respiration"]=("atlas","territories.json","coupled-respiration-experiment.json","pulmo.coupled-respiration-experiment/1","territories_sha256")
MODES["dynamic_respiration"]=("atlas","territories.json","dynamic-respiration-experiment.json","pulmo.dynamic-respiration-experiment/1","territories_sha256")
MODES["regional_twin"]=("atlas","vascular.json","regional-twin-experiment.json","pulmo.regional-twin-experiment/1","atlas_vascular_sha256")
MODES["spatial_twin"]=("atlas","network-graph.json","spatial-twin-experiment.json","pulmo.spatial-twin-experiment/1","graph_sha256")
REFINEMENT_MODE="anatomy_refinement"
REFINEMENT_PROFILE="DT08.4-R1-R5-HOSTED/1"
REFINEMENT_ENGINE=Path(__file__).resolve().parent/"experimental"/"anatomy"/"dt08_hosted_refinement.py"
REFINEMENT_SOURCES={"lung-model/lobes.nii.gz","airway.nii.gz","atlas/artery-mask.nii.gz","atlas/vein-mask.nii.gz","atlas/terminal-territories.nii.gz","atlas/network-graph.json","atlas/territories.json","atlas/quality.json","atlas/surfaces/quality.json","atlas/surfaces/atlas.glb"}
REFINEMENT_FILES={"candidate-lobes.nii.gz","bilateral-uncertainty.nii.gz","LLL.npz","RLL.npz","lower-lobes-review.glb","candidate-network-paths.json","candidate-territories.nii.gz","candidate-territories.json","candidate-atlas-review.glb"}
MODES[REFINEMENT_MODE]=("","anatomy-receipt.json","report.json","pulmo.dt08-refinement/1","source_receipt_sha256")
MECHANICS={"linear_solid","hyperelastic_solid","coupled_fsi","fsi_sensitivity"}
PENDING={"QUEUED","RUNNING","WAITING_STORAGE"}
MAX_REQUEST=65536
MAX_EXPERIMENTS=12
RESERVE=256*1024**2
TIMEOUT=300
ANATOMY_ASSETS={"geometry.json","airway.nii.gz","airway-surface/airway.glb","airway-surface/reconstruction.json","airway-surface/fidelity.json",
                "airway-mask/topology.json","airway-mask/airway-skeleton.json","branches/branch-analysis.json",
                "branches/branch-graph.json","branches/branch-morphometry.json","branches/spatial-evidence.json","branches/passage-bounds.json","domain/domain.json","domain/surface.npz",
                "domain/surface-quality.json","domain/volume-mesh.npz","domain/volume-quality.json","domain/boundary-face-index.json","pulmonary-evidence/quality.json","pulmonary-evidence/lung-field-candidate.nii.gz","lung-model/quality.json","lung-model/lobes.nii.gz","lung-model/left-lung.nii.gz","lung-model/right-lung.nii.gz","lung-model/whole-lung.nii.gz","lung-model/overlay.json"}

def w():
    import hosted_workflow
    return hosted_workflow

def enabled():
    return os.getenv("PULMO_RESEARCH_PHYSIOLOGY")=="1" and w().enabled()

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def is_hash(value):
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value) is not None

def verified_anatomy(case):
    flow=w()
    state=flow.status(case)
    if state["state"]!="ANATOMY_REVIEW_PENDING":
        cases.fail(409,"ANATOMY_NOT_AVAILABLE")
    receipt=flow.read(case/"receipt.json")
    flow.verify_source(case,receipt)
    normalized=flow.verify_output(case,case/"normalized",receipt)
    req=state["anatomy_request"]
    if normalized["sha256"]!=req["normalized_sha256"]:
        raise ValueError("Normalized identity mismatch")
    summary=anatomy.verify_package(case/"anatomy",req)
    if summary!=state["anatomy"]:
        raise ValueError("Anatomy state mismatch")
    return summary

def job_dir(case,job_id):
    if not is_hash(job_id):
        cases.fail(404,"EXPERIMENT_NOT_FOUND")
    path=case/"experiments"/job_id
    if (case/"experiments").is_symlink() or path.is_symlink() or (path/"request.json").is_symlink() or not (path/"request.json").is_file():
        cases.fail(404,"EXPERIMENT_NOT_FOUND")
    return path

def request_of(job):
    value=w().read(job/"request.json")
    if digest(value)!=job.name or value["schema"]!="pulmo.hosted-experiment-request/1":
        raise ValueError("Request identity mismatch")
    return value

def job_status(job):
    value=w().read(job/"state.json")
    if value["experiment_id"]!=job.name:
        raise ValueError("Experiment state mismatch")
    return value

def set_state(job,state,**extra):
    previous=job_status(job) if (job/"state.json").is_file() else {}
    extra.setdefault("manual_retries",previous.get("manual_retries",0))
    if "created_at" in previous: extra.setdefault("created_at",previous["created_at"])
    extra.setdefault("updated_at",datetime.now(timezone.utc).isoformat())
    value={"schema":"pulmo.hosted-experiment-state/1","experiment_id":job.name,"state":state,
           "review":"PENDING","clinical_navigation_allowed":False,**extra}
    w().atomic(job/"state.json",value)
    return value

def check_file(root,rel,meta):
    path=root/rel
    if path.is_symlink() or path.resolve()!=path.absolute() or not path.is_file() or path.stat().st_size!=meta["bytes"] or w().sha(path)!=meta["sha256"]:
        raise ValueError("Asset integrity mismatch")
    return path

def result_inventory(folder):
    result={}
    for p in sorted(folder.rglob("*")):
        rel=p.relative_to(folder).as_posix()
        if p.is_symlink() or len(p.relative_to(folder).parts)>2:
            raise ValueError("Unexpected result entry")
        if p.is_dir():
            if rel not in ("fluid","solid","source"): raise ValueError("Unexpected result directory")
            continue
        if not p.is_file(): raise ValueError("Unexpected result entry")
        if rel!="publication.json":
            result[rel]={"bytes":p.stat().st_size,"sha256":w().sha(p)}
    if not result or len(result)>32 or sum(v["bytes"] for v in result.values())>RESERVE:
        raise ValueError("Result budget exceeded")
    return result

def verify_result(job,folder=None):
    folder=folder or job/"result"
    req=request_of(job)
    pub=w().read(folder/"publication.json")
    if pub["schema"]!="pulmo.hosted-publication/1" or pub["experiment_id"]!=job.name or pub["request"]!=req or pub["assets"]!=result_inventory(folder):
        raise ValueError("Publication mismatch")
    _,_,manifest,schema,identity=MODES[req["mode"]]
    index=w().read(folder/manifest)
    if index["schema"]!=schema or index[identity]!=req["parent_sha256"] or index["clinical_navigation_allowed"] is not False or index["review"]!="PENDING":
        raise ValueError("Result lineage mismatch")
    if w().read(folder/"experiment.json")!=req["parameters"]:
        raise ValueError("Parameter lineage mismatch")
    if req["mode"]==REFINEMENT_MODE:
        # The candidate is a distinct publication, not an eligible physiological parent.
        receipt_path=job.parent.parent/"anatomy"/"anatomy-receipt.json"
        receipt=w().read(receipt_path)
        if (w().sha(receipt_path)!=req["anatomy_receipt_sha256"] or req["parent_sha256"]!=req["anatomy_receipt_sha256"] or index.get("source_ct_sha256")!=receipt["request"]["normalized_sha256"] or index.get("profile")!=REFINEMENT_PROFILE or req["parameters"]!={"profile":REFINEMENT_PROFILE} or index.get("physiology_promotion_allowed") is not False):raise ValueError("Refinement publication lineage mismatch")
        if index.get("source_artifacts")!={name:receipt["assets"][name] for name in REFINEMENT_SOURCES}:raise ValueError("Refinement sources mismatch")
        derived={k:v for k,v in pub["assets"].items() if k not in {"experiment.json","report.json"}}
        if set(derived)-REFINEMENT_FILES or index.get("candidate_artifacts")!=derived:raise ValueError("Refinement output inventory mismatch")
        if index["R1"]["state"]=="BLOCKED":
            if derived or index.get("R5") is not None:raise ValueError("Blocked candidate contains derived geometry")
        elif index["R1"]["state"]=="CANDIDATE_REVIEW_PENDING":
            required={"candidate-lobes.nii.gz","bilateral-uncertainty.nii.gz","candidate-network-paths.json","candidate-territories.nii.gz","candidate-territories.json"}
            if not required<=set(derived) or index["R5"]["coupled_physiology_allowed"] is not False or index["R5"]["source_hashes_reverified"] is not True:raise ValueError("Refinement evidence incomplete")
            for name in ("LLL","RLL"):
                if (index["R2"][name]["state"]=="CANDIDATE_REVIEW_PENDING")!=(name+".npz" in derived):raise ValueError("Refinement mesh mismatch")
        else:raise ValueError("Unknown refinement state")
        display=index["display"]
        if display.get("display_only") is not True or display.get("clinical_navigation_allowed") is not False:raise ValueError("Display review flags mismatch")
        if display["state"]=="DISPLAY_REVIEW_PENDING":
            if display.get("asset")!="candidate-atlas-review.glb" or display["asset"] not in derived or display.get("profile")!="DT08.4-REVIEW-DISPLAY/1" or display.get("native_network_source")!=receipt["assets"]["atlas/surfaces/atlas.glb"] or display.get("native_geometry_replaced") is not False or display.get("candidate_paths_rendered") is not False or set(display.get("layers",{}))!={"LUL","LLL","RUL","RML","RLL","airway","artery","vein"} or not 0<display["triangles"]<=1800000 or display["triangles"]!=sum(row["faces"] for row in display["layers"].values()):raise ValueError("Refinement display identity mismatch")
        elif display["state"]!="BLOCKED" or "candidate-atlas-review.glb" in derived:raise ValueError("Unexpected refinement display")
        return pub
    for name,meta in index["assets"].items():
        if name not in pub["assets"] or pub["assets"][name]!=meta:
            raise ValueError("Manifest asset mismatch")
    return pub

def parent_for(case,mode,parent_id,summary):
    sub,index,_,_,_=MODES[mode]
    if mode==REFINEMENT_MODE:
        if parent_id is not None:cases.fail(400,"UNEXPECTED_PARENT_EXPERIMENT")
        if not REFINEMENT_SOURCES<=set(summary["assets"]):cases.fail(409,"REFINEMENT_SOURCE_UNAVAILABLE")
        parent=case/"anatomy"
        return parent,w().sha(parent/"anatomy-receipt.json")
    if mode=="prepare_wall_domains":
        if parent_id is not None: cases.fail(400,"UNEXPECTED_PARENT_EXPERIMENT")
        if "regions/airway-wall/mask.nii.gz" not in summary["assets"]: cases.fail(409,"WALL_CANDIDATE_UNAVAILABLE")
        parent=case/"anatomy"
        return parent,w().sha(parent/"anatomy-receipt.json")
    if mode in MECHANICS:
        parent=job_dir(case,parent_id)
        if request_of(parent)["mode"]!="prepare_wall_domains" or job_status(parent)["state"]!="RESULT_REVIEW_PENDING":
            cases.fail(409,"REVIEWED_PREPARATION_REQUIRED")
        pub=verify_result(parent)
        if request_of(parent)["anatomy_receipt_sha256"]!=w().sha(case/"anatomy"/"anatomy-receipt.json"):
            cases.fail(409,"ANATOMY_CHANGED")
        return parent/"result",pub["assets"][index]["sha256"]
    if mode=="cardiopulmonary":
        parent=job_dir(case,parent_id)
        req=request_of(parent)
        if req["mode"]!="coupled_respiration" or job_status(parent)["state"]!="RESULT_REVIEW_PENDING":
            cases.fail(409,"COUPLED_RESPIRATION_PARENT_REQUIRED")
        if req["anatomy_receipt_sha256"]!=w().sha(case/"anatomy"/"anatomy-receipt.json"):
            cases.fail(409,"ANATOMY_CHANGED")
        pub=verify_result(parent)
        return parent/"result",pub["assets"][index]["sha256"]
    if mode=="transient_airway":
        parent=job_dir(case,parent_id)
        if request_of(parent)["mode"]!="steady_airway" or job_status(parent)["state"]!="RESULT_REVIEW_PENDING":
            cases.fail(409,"STEADY_PARENT_REQUIRED")
        pub=verify_result(parent)
        folder=parent/"result"
        return folder,pub["assets"][index]["sha256"]
    if parent_id is not None:
        cases.fail(400,"UNEXPECTED_PARENT_EXPERIMENT")
    if mode=="coupled_respiration" and not {"atlas/quality.json","lung-model/lobes.nii.gz","atlas/territories.json"}<=set(summary["assets"]):cases.fail(409,"LOBAR_GEOMETRY_REQUIRED")
    if mode=="dynamic_respiration" and not {"atlas/quality.json","lung-model/lobes.nii.gz","atlas/territories.json"}<=set(summary["assets"]):cases.fail(409,"LOBAR_GEOMETRY_REQUIRED")
    if mode=="spatial_twin" and "atlas/territories.json" not in summary["assets"]: cases.fail(409,"TERRITORY_ASSET_UNAVAILABLE")
    rel=sub+"/"+index
    if rel not in summary["assets"]:
        cases.fail(409,"GEOMETRY_ASSET_UNAVAILABLE")
    if mode in ("fluid_fem","transient_fem") and (summary["domain"].get("volume_mesh") is not True or summary["domain"].get("solver_budget_exceeded") is True):
        cases.fail(409,"VOLUME_DOMAIN_REQUIRED")
    return case/"anatomy"/sub,summary["assets"][rel]["sha256"]

def queue(case,data,*,include_disposition=False):
    if not enabled():
        cases.fail(503,"PHYSIOLOGY_NOT_CONFIGURED")
    if not isinstance(data,dict) or set(data)!={"mode","parent_experiment_id","parent_sha256","parameters","review_attested"} or data["review_attested"] is not True:
        cases.fail(400,"EXPLICIT_RESEARCH_REVIEW_REQUIRED")
    mode=data["mode"]
    if not isinstance(mode,str) or mode not in MODES or not isinstance(data["parameters"],dict) or not is_hash(data["parent_sha256"]):
        cases.fail(400,"EXPERIMENT_CONFIGURATION_REQUIRED")
    if mode==REFINEMENT_MODE and data["parameters"]!={"profile":REFINEMENT_PROFILE}:
        cases.fail(400,"REFINEMENT_PROFILE_REQUIRED")
    try:
        if len(json.dumps(data,allow_nan=False))>MAX_REQUEST:
            cases.fail(413,"EXPERIMENT_REQUEST_BUDGET")
        summary=verified_anatomy(case)
        _,actual=parent_for(case,mode,data["parent_experiment_id"],summary)
        if mode=="coupled_respiration" and data["parameters"].get("surface_representation")!="MASK_DERIVED_DISPLAY" and not {"atlas/surfaces/atlas.glb","atlas/surfaces/quality.json"}<=set(summary["assets"]):cases.fail(409,"NATIVE_LOBAR_SURFACE_REQUIRED")
        if actual!=data["parent_sha256"]:
            cases.fail(409,"PARENT_HASH_MISMATCH")
        req={"schema":"pulmo.hosted-experiment-request/1",**data,
             "anatomy_receipt_sha256":w().sha(case/"anatomy"/"anatomy-receipt.json")}
        # Geometry revision is server-owned; preserve prior published requests
        # and permit the same physical parameters to produce a new display.
        if mode=="coupled_respiration" and data["parameters"].get("surface_representation")=="MASK_DERIVED_DISPLAY":
            req["display_refinement_profile"]="AR07/1"
        if mode=="coupled_respiration":
            req["network_motion_profile"]="AR09-10/1"
            req["interface_motion_profile"]="AR11-12/1"
            req["temporal_audit_profile"]="AR13-14/1"
        key=digest(req)
        root=case/"experiments"
        root.mkdir(mode=0o700,exist_ok=True)
        if root.is_symlink(): raise ValueError("Unsafe experiment directory")
        dest=root/key
        if dest.exists():
            if request_of(dest)!=req:
                raise ValueError("Experiment request collision")
            return {**job_view(dest),"reused":True} if include_disposition else job_status(dest)
        if len([p for p in root.iterdir() if is_hash(p.name)])>=MAX_EXPERIMENTS:
            cases.fail(507,"EXPERIMENT_COUNT_BUDGET")
        import tempfile
        stage=Path(tempfile.mkdtemp(prefix=".queue-",dir=root))
        try:
            w().atomic(stage/"request.json",req)
            now=datetime.now(timezone.utc).isoformat()
            w().atomic(stage/"state.json",{"created_at":now,"updated_at":now,"mode":mode,"schema":"pulmo.hosted-experiment-state/1","experiment_id":key,
                    "state":"QUEUED","review":"PENDING","clinical_navigation_allowed":False})
            stage.rename(dest)
            cases.syncdir(root)
        finally:
            if stage.exists(): shutil.rmtree(stage,ignore_errors=True)
        return {**job_view(dest),"reused":False} if include_disposition else job_status(dest)
    except (ValueError,TypeError,KeyError,OSError):
        cases.fail(409,"EXPERIMENT_INTEGRITY_OR_CONFIGURATION_FAILURE")

def job_paths(case):
    root=case/"experiments"
    if root.is_symlink(): raise ValueError("Unsafe experiment directory")
    if not root.is_dir(): return []
    return [p for p in root.iterdir() if is_hash(p.name) and p.is_dir() and not p.is_symlink()]

def file_date(path):
    return datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat()

def job_view(job):
    state=job_status(job);req=request_of(job)
    return {**state,"mode":req["mode"],"parent_experiment_id":req.get("parent_experiment_id"),
        "created_at":state.get("created_at") or file_date(job/"request.json"),
        "created_at_source":"RECORDED" if state.get("created_at") else "REQUEST_FILE_MTIME",
        "updated_at":state.get("updated_at") or file_date(job/"state.json")}

def list_jobs(case):
    jobs=[job_view(p) for p in job_paths(case)]
    for row in jobs:
        row["dependent_experiment_ids"]=[x["experiment_id"] for x in jobs if x["parent_experiment_id"]==row["experiment_id"]]
    return sorted(jobs,key=lambda x:(x["created_at"],x["experiment_id"]),reverse=True)

def delete_experiment(case,job_id):
    """Only leaf runs may be withdrawn, under the shared worker lock."""
    job=job_dir(case,job_id)
    request_of(job)
    if job_status(job)["state"]=="RUNNING": cases.fail(409,"EXPERIMENT_PROCESSING")
    for sibling in job_paths(case):
        if sibling!=job and request_of(sibling).get("parent_experiment_id")==job_id:
            cases.fail(409,"EXPERIMENT_HAS_DEPENDENTS")
    complete=cases.remove_tree(job,"experiment")
    return {"experiment_id":job_id,"deleted":True,"cleanup_pending":not complete}

def pending(case):
    return [p for p in sorted(job_paths(case)) if job_status(p)["state"] in PENDING]

def run_job(case,job):
    flow=w()
    work=job/".work"
    dest=job/"result"
    try:
        req=request_of(job)
        summary=verified_anatomy(case)
        if flow.sha(case/"anatomy"/"anatomy-receipt.json")!=req["anatomy_receipt_sha256"]:
            raise ValueError("Anatomy changed")
        parent,actual=parent_for(case,req["mode"],req["parent_experiment_id"],summary)
        if actual!=req["parent_sha256"]: raise ValueError("Parent changed")
        if dest.exists():
            verify_result(job)
            set_state(job,"RESULT_REVIEW_PENDING",mode=req["mode"])
            return
        if work.exists():
            if work.is_symlink(): raise ValueError("Unsafe work path")
            shutil.rmtree(work)
        root=case.parent.parent
        used=sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())
        if used+RESERVE>cases.TOTAL_BYTES or shutil.disk_usage(root).free<RESERVE+cases.RESERVE:
            set_state(job,"WAITING_STORAGE",mode=req["mode"])
            return
        work.mkdir(mode=0o700)
        set_state(job,"RUNNING",mode=req["mode"])
        flow.atomic(work/"parameters.json",req["parameters"])
        env={"PATH":os.defpath,"HOME":str(work),"TMPDIR":str(work),"OPENBLAS_NUM_THREADS":"1",
             "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"}
        if req["mode"]=="coupled_respiration" and req["parameters"].get("surface_representation")=="MASK_DERIVED_DISPLAY":env["PULMO_MOTION_DISPLAY_PROFILE"]=req.get("display_refinement_profile","AR01-03/1")
        if req["mode"]=="coupled_respiration":
            env["PULMO_NETWORK_MOTION_PROFILE"]=req.get("network_motion_profile","LEGACY")
            env["PULMO_INTERFACE_MOTION_PROFILE"]=req.get("interface_motion_profile","LEGACY")
            env["PULMO_TEMPORAL_AUDIT_PROFILE"]=req.get("temporal_audit_profile","LEGACY")
        if req["mode"]==REFINEMENT_MODE:
            anatomy.run_group([sys.executable,str(REFINEMENT_ENGINE),str(parent),str(case/"normalized"/"source.nii"),actual,str(work/"package")],env,work,600)
        else:
            anatomy.run_group([sys.executable,str(ENGINE),req["mode"],str(parent),str(work/"parameters.json"),str(work/"package")],env,work,TIMEOUT)
        summary=verified_anatomy(case)
        if flow.sha(case/"anatomy"/"anatomy-receipt.json")!=req["anatomy_receipt_sha256"] or parent_for(case,req["mode"],req["parent_experiment_id"],summary)[1]!=actual:
            raise ValueError("Inputs changed")
        package=work/"package"
        if req["mode"]=="cardiopulmonary":
            child=flow.read(package/"cardiopulmonary-experiment.json")
            source=flow.read(parent/"coupled-respiration-experiment.json")
            if child.get("ct_sha256")!=source.get("ct_sha256") or child.get("parameters")!=req["parameters"]:
                raise ValueError("Cardiopulmonary source mismatch")
        if req["mode"]=="coupled_respiration":
            coupled=flow.read(package/"coupled-respiration-experiment.json")
            needed=[("atlas_quality_sha256","atlas/quality.json"),("lobes_mask_sha256","lung-model/lobes.nii.gz")]
            if req["parameters"].get("surface_representation")=="MASK_DERIVED_DISPLAY":
                display=flow.read(package/"motion-display-quality.json")
                if coupled.get("surface_representation")!="MASK_DERIVED_DISPLAY" or display.get("schema")!="pulmo.motion-display/1" or display.get("display_only") is not True or display.get("ct_sha256")!=coupled.get("ct_sha256") or display.get("lobes_mask_sha256")!=coupled.get("lobes_mask_sha256") or display.get("display_sha256")!=coupled.get("display_surface_sha256") or set(display.get("layers",{}))!={"LUL","LLL","RUL","RML","RLL"}:raise ValueError("Motion display lineage mismatch")
                refinement=display.get("refinement",{})
                partition=refinement.get("partition",{})
                if refinement.get("profile")!=req.get("display_refinement_profile","AR01-03/1") or set(refinement.get("source_lobes",{}))!=set(display["layers"]) or partition.get("state") not in {"SHARED_PARTITION","LEGACY_FALLBACK"}:
                    raise ValueError("Motion refinement provenance mismatch")
                if refinement["profile"]=="AR07/1":
                    import math
                    spacing=refinement.get("native_spacing_mm",[])
                    if len(spacing)!=3 or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in spacing):raise ValueError("Invalid native spacing")
                    diagonal=math.hypot(*spacing)
                    for layer in display["layers"].values():
                        f=layer.get("fidelity",{})
                        if f.get("method")!="BIDIRECTIONAL_AREA_SAMPLED_NEAREST_POINT/1" or f.get("samples_per_direction")!=24000 or f.get("state") not in {"WITHIN_DESCRIPTIVE_GUARD","REVIEW_REQUIRED"}:
                            raise ValueError("Motion fidelity evidence mismatch")
                        for key in ("source_face_area_mm2","display_area_mm2","voxel_diagonal_mm","candidate_p95_limit_mm"):
                            if not isinstance(f.get(key),(int,float)) or not math.isfinite(f[key]) or f[key]<=0:raise ValueError("Invalid fidelity scale")
                        if abs(f["voxel_diagonal_mm"]-diagonal)>1e-8 or abs(f["candidate_p95_limit_mm"]-max(4.,2*diagonal))>1e-8:raise ValueError("Fidelity sampling scale mismatch")
                        for key in ("display_to_source","source_to_display"):
                            q=f.get(key,{})
                            if any(not isinstance(q.get(k),(int,float)) or not math.isfinite(q[k]) or q[k]<0 for k in ("rms_mm","median_mm","p95_mm","sample_max_mm","within_voxel_diagonal_fraction")) or q["median_mm"]>q["p95_mm"] or q["p95_mm"]>q["sample_max_mm"] or q["within_voxel_diagonal_fraction"]>1:raise ValueError("Invalid fidelity metrics")
                        if (f["state"]=="WITHIN_DESCRIPTIVE_GUARD")!=(max(f[k]["p95_mm"] for k in ("display_to_source","source_to_display"))<=f["candidate_p95_limit_mm"]):raise ValueError("Fidelity state mismatch")
                        if partition["state"]=="SHARED_PARTITION":
                            if f["state"]!="WITHIN_DESCRIPTIVE_GUARD":raise ValueError("Shared fidelity guard failed")
                            before=f.get("unfaired_candidate",{})
                            if any(not isinstance(before.get(k,{}).get(m),(float,int)) or not math.isfinite(before[k][m]) or f[k][m]>before[k][m]+.1500001 for k in ("display_to_source","source_to_display") for m in ("p95_mm","rms_mm")):raise ValueError("Fairing fidelity guard mismatch")
                if partition["state"]=="SHARED_PARTITION":
                    if any(partition.get(k)!=0 for k in ("overlap_samples","unassigned_inside_samples","outside_samples")) or partition.get("new_contact_pairs")!=[]:
                        raise ValueError("Motion shared partition guard mismatch")
                    for layer in display["layers"].values():
                        fair=layer.get("fairing",{})
                        if not (0<=fair.get("max_shift_mm",-1)<=.85 and 0<=fair.get("free_vertex_laplacian_rms_after_mm",-1)<=fair.get("free_vertex_laplacian_rms_before_mm",-1)+1e-10 and fair.get("triangle_orientation_guard_passed") is True):
                            raise ValueError("Motion exterior fairing guard mismatch")
                for key,rel in (("display_surface_sha256","motion-display.glb"),("display_quality_sha256","motion-display-quality.json")):
                    if coupled.get(key)!=flow.sha(package/rel) or coupled.get("assets",{}).get(rel,{}).get("sha256")!=coupled.get(key):raise ValueError("Motion display asset mismatch")
            else:needed.extend([("native_surface_sha256","atlas/surfaces/atlas.glb"),("surface_quality_sha256","atlas/surfaces/quality.json")])
            for key,rel in needed:
                if coupled.get(key)!=summary["assets"][rel]["sha256"]:raise ValueError("Coupled respiratory source mismatch")
            if coupled.get("parameters")!=req["parameters"]:raise ValueError("Coupled parameter mismatch")
            if req["parameters"]["boundary"].get("constraint_profile")=="APEX_TO_BASE/1":
                from r6_coupled_respiration import verify_boundary_evidence
                verify_boundary_evidence(coupled)
            if req.get("network_motion_profile")=="AR09-10/1":
                from r6_network_motion import validate_evidence
                validate_evidence(coupled["network_motion"],coupled["last_cycle"]["frames"],summary["assets"].get("atlas/network-graph.json",{}).get("sha256"))
            elif "network_motion" in coupled:raise ValueError("Unexpected network motion profile")
            if req.get("interface_motion_profile")=="AR11-12/1":
                from r6_interface_motion import validate_evidence
                validate_evidence(coupled["interface_motion"],coupled)
                if req["parameters"].get("surface_representation")=="MASK_DERIVED_DISPLAY":
                    source_contacts=partition.get("source_interfaces",{})
                    for key,row in coupled["interface_motion"]["contacts"].items():
                        original=source_contacts.get(key,{})
                        if original.get("faces")!=row["source_faces_by_axis"] or abs(original.get("area_mm2",-1)-row["source_area_mm2"])>1e-6*max(1.,row["source_area_mm2"]):raise ValueError("Interface source contact mismatch")
            elif "interface_motion" in coupled:raise ValueError("Unexpected interface motion profile")
            if req.get("temporal_audit_profile")=="AR13-14/1":
                from r6_temporal_audit import validate_evidence
                validate_evidence(coupled["temporal_audit"],coupled)
            elif "temporal_audit" in coupled:raise ValueError("Unexpected temporal audit profile")
        if req["mode"]=="dynamic_respiration":
            dynamic=flow.read(package/"dynamic-respiration-experiment.json")
            if dynamic.get("atlas_quality_sha256")!=summary["assets"]["atlas/quality.json"]["sha256"] or dynamic.get("lobes_mask_sha256")!=summary["assets"]["lung-model/lobes.nii.gz"]["sha256"] or dynamic.get("parameters")!=req["parameters"]:
                raise ValueError("Dynamic respiration source mismatch")
        if req["mode"]=="regional_twin":
            comparison=flow.read(package/"regional-twin-experiment.json").get("structure_function")
            if not isinstance(comparison,dict) or comparison.get("hydraulic_sha256")!=summary["assets"].get("atlas/hydraulic-quality.json",{}).get("sha256"):
                raise ValueError("Regional comparison lineage mismatch")
        flow.atomic(package/"publication.json",{"schema":"pulmo.hosted-publication/1",
            "experiment_id":job.name,"request":req,"assets":result_inventory(package)})
        verify_result(job,package)
        for p in package.rglob("*"):
            if p.is_file():
                with p.open("rb") as stream: os.fsync(stream.fileno())
        for p in package.iterdir():
            if p.is_dir(): cases.syncdir(p)
        cases.syncdir(package)
        package.rename(dest)
        cases.syncdir(job)
        set_state(job,"RESULT_REVIEW_PENDING",mode=req["mode"])
    except subprocess.TimeoutExpired:
        set_state(job,"FAILED",reason="EXECUTION_TIMEOUT")
    except subprocess.CalledProcessError:
        set_state(job,"FAILED",reason="ENGINE_REJECTED_CONFIGURATION_OR_RESOURCE_FAILURE")
    except (ValueError,KeyError,TypeError,OSError,HTTPException):
        set_state(job,"FAILED",reason="INTEGRITY_OR_STORAGE_FAILURE")
    finally:
        if work.is_dir() and not work.is_symlink():
            shutil.rmtree(work,ignore_errors=True)

def catalogue(case):
    summary=verified_anatomy(case)
    assets={}
    def add(group,root,rel,meta):
        asset_id=digest({"group":group,"path":rel,"sha256":meta["sha256"]})
        assets[asset_id]=({"asset_id":asset_id,"group":group,"name":rel,**meta},root,rel)
    receipt=case/"anatomy"/"anatomy-receipt.json"
    add("anatomy",case/"anatomy","anatomy-receipt.json",{"bytes":receipt.stat().st_size,"sha256":w().sha(receipt)})
    for rel,meta in summary["assets"].items():
        if rel in ANATOMY_ASSETS or rel in {"atlas/quality.json","atlas/morphometry-quality.json","atlas/hydraulic-quality.json","atlas/territories.json","atlas/vascular.json","atlas/network-graph.json","atlas/artery-mask.nii.gz","atlas/vein-mask.nii.gz","atlas/lobar-interfaces.nii.gz","atlas/terminal-territories.nii.gz","atlas/surfaces/quality.json","atlas/surfaces/atlas.glb","atlas/surfaces/atlas-display.glb"} or re.fullmatch(r"atlas/surfaces/(LUL|LLL|RUL|RML|RLL|airway|artery|vein)\.stl",rel) or rel=="regions/index.json" or re.fullmatch(r"regions/(artery|vein|airway-wall)/(mask\.nii\.gz|region\.json|branches/(branch-analysis|branch-graph|branch-morphometry)\.json|domain/(domain\.json|surface\.npz|surface-quality\.json|volume-mesh\.npz|volume-quality\.json))",rel):
            add("anatomy",case/"anatomy",rel,meta)
    for job in list_jobs(case):
        if job["state"]!="RESULT_REVIEW_PENDING": continue
        folder=job_dir(case,job["experiment_id"])
        publication=verify_result(folder)
        if publication["request"]["anatomy_receipt_sha256"]!=w().sha(receipt):
            continue
        publication_path=folder/"result"/"publication.json"
        add(job["experiment_id"],folder/"result","publication.json",{"bytes":publication_path.stat().st_size,"sha256":w().sha(publication_path)})
        for rel,meta in publication["assets"].items():
            add(job["experiment_id"],folder/"result",rel,meta)
    return assets

def asset(case,asset_id):
    if not is_hash(asset_id): cases.fail(404,"ASSET_NOT_FOUND")
    entry=catalogue(case).get(asset_id)
    if entry is None: cases.fail(404,"ASSET_NOT_FOUND")
    meta,root,rel=entry
    return check_file(root,rel,meta),meta





# Scoped transfer of an already-published atlas. The normal catalogue still
# performs full package verification; this path checks the publication lineage
# and every requested byte, without hashing unrelated experiments or CT volumes.
CONTEXT_ASSETS=("atlas/quality.json","atlas/surfaces/quality.json","atlas/surfaces/atlas.glb")
def network_context_asset(case,asset_id,atlas_sha):
    if not is_hash(asset_id) or not is_hash(atlas_sha):
        cases.fail(404,"ASSET_NOT_FOUND")
    state=w().status(case)
    if state["state"]!="ANATOMY_REVIEW_PENDING":
        cases.fail(409,"ANATOMY_NOT_AVAILABLE")
    root=case/"anatomy"
    manifest=state["anatomy"]["assets"]
    atlas_meta=manifest["atlas/quality.json"]
    if atlas_meta["sha256"]!=atlas_sha or state["anatomy"]["atlas"]["quality_sha256"]!=atlas_sha:
        raise ValueError("Atlas publication changed")
    receipt_path=root/"anatomy-receipt.json"
    if receipt_path.resolve()!=receipt_path.absolute() or not receipt_path.is_file():
        raise ValueError("Anatomy receipt unavailable")
    receipt=w().read(receipt_path)
    if receipt["schema"]!="pulmo.hosted-anatomy/1" or receipt["request"]!=state["anatomy_request"] or receipt["assets"]!=manifest:
        raise ValueError("Anatomy manifest changed")
    atlas=w().read(check_file(root,"atlas/quality.json",atlas_meta))
    if (atlas["schema"]!="pulmo.computational-atlas/1" or atlas["ct_sha256"]!=state["normalized"]["sha256"]
        or atlas["ct_sha256"]!=receipt["request"]["normalized_sha256"] or atlas["clinical_navigation_allowed"] is not False
        or atlas["state"] not in ("REVIEW_PENDING","PARTIAL_REVIEW_PENDING")):
        raise ValueError("Atlas lineage changed")
    for rel in CONTEXT_ASSETS:
        meta=manifest.get(rel)
        if not meta or digest({"group":"anatomy","path":rel,"sha256":meta["sha256"]})!=asset_id:
            continue
        if rel!="atlas/quality.json" and atlas["assets"].get(rel)!=meta:
            raise ValueError("Atlas inventory mismatch")
        return check_file(root,rel,meta),{"asset_id":asset_id,"group":"anatomy","name":rel,**meta}
    cases.fail(404,"ASSET_NOT_FOUND")

