"""AUT-C04/C05: durable, serial, opt-in normalization of research case receipts."""
import asyncio
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from uuid import UUID
from fastapi import HTTPException
import hosted_cases as cases
import hosted_anatomy_runner as anatomy
import hosted_experiments as experiments

WORK_RESERVE=1024**3
DEADLINE=120
ENGINE=Path(__file__).resolve().with_name("hosted_normalize.py")

def enabled():
    return os.getenv("PULMO_RESEARCH_NORMALIZATION")=="1" and cases.config() is not None

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def atomic(path,value):
    fd,name=tempfile.mkstemp(prefix=".workflow-",dir=path.parent)
    try:
        with os.fdopen(fd,"w") as f:
            json.dump(value,f,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name,path)
        cases.syncdir(path.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)

def status(case):
    try:
        return read(case/"workflow.json")
    except FileNotFoundError:
        return {"schema":"pulmo.case-workflow/1","state":"RECEIVED_UNVALIDATED",
                "clinical_navigation_allowed":False}
    except (ValueError,OSError):
        return {"schema":"pulmo.case-workflow/1","state":"WORKFLOW_STATE_UNAVAILABLE",
                "clinical_navigation_allowed":False}

def transition(case,state,**extra):
    value={"schema":"pulmo.case-workflow/1","state":state,
           "updated_at":datetime.now(timezone.utc).isoformat(),
           "clinical_navigation_allowed":False,**extra}
    atomic(case/"workflow.json",value)
    return value

def verify_source(case,receipt):
    src=case/"source.bin"
    if src.is_symlink() or not src.is_file() or src.stat().st_size!=receipt["source"]["bytes"] or sha(src)!=receipt["source"]["sha256"]:
        raise ValueError("Source integrity mismatch")
    return src

def verify_output(case,folder,receipt):
    report=read(folder/"intake.json")
    volume=folder/"source.nii"
    if report["schema"]!="pulmo.imaging-intake/1" or report["study_id"]!=case.name or report["original_sha256"]!=receipt["source"]["sha256"] or report["source_kind"]!=receipt["source"]["kind"]:
        raise ValueError("Normalization identity mismatch")
    info=report["normalized"]
    if volume.is_symlink() or info["path"]!="source.nii" or volume.stat().st_size!=info["bytes"] or sha(volume)!=info["sha256"]:
        raise ValueError("Normalization asset mismatch")
    out={"sha256":info["sha256"],"bytes":info["bytes"],"shape":info["shape"],
            "spacing_mm":info["spacing_mm"],"voxel_to_ras_mm":info["voxel_to_ras_mm"],
            "intensity_range":info["intensity_range"],"quantity_evidence":report["quantity_evidence"]}
    # Historic verified packages remain readable, but never claim new QC evidence.
    q=info.get("quality")
    if q is not None:
        if (not isinstance(q,dict) or q.get("schema")!="pulmo.ct-intake-quality/1" or
            q.get("source_sha256")!=info["sha256"] or q.get("shape")!=info["shape"] or
            q.get("spacing_mm")!=info["spacing_mm"] or q.get("intensity_range")!=info["intensity_range"] or
            q.get("quantity_evidence")!=report["quantity_evidence"] or
            q.get("technical_status") not in ("PASS","PASS_WITH_REVIEW_FLAGS") or
            q.get("clinical_navigation_allowed") is not False or
            q.get("deidentification_certified") is not False or
            q.get("anatomical_coverage_validated") is not False or
            type(q.get("voxel_count")) is not int or q["voxel_count"]!=math.prod(info["shape"]) or
            not isinstance(q.get("review_flags"),list) or
            any(not isinstance(flag,str) for flag in q["review_flags"])):
            raise ValueError("Normalization QC identity mismatch")
        out["quality"]=q
    return out

def run_case(case):
    """Call only while holding the shared storage lock. No implicit review approval."""
    current=status(case)["state"]
    if current not in ("RECEIVED_UNVALIDATED","WAITING_STORAGE","NORMALIZING"):
        return
    work=case/".normalize-work"
    output=case/"normalized"
    try:
        receipt=read(case/"receipt.json")
        if receipt["schema"]!="pulmo.case-receipt/1" or receipt["case_id"]!=case.name:
            raise ValueError("Receipt identity mismatch")
        src=verify_source(case,receipt)
        kind=receipt["source"]["kind"]
        quantity=receipt.get("ct_quantity_declaration")
        if kind in ("nifti_candidate","gzip_nifti_candidate") and quantity!="HU":
            transition(case,"AWAITING_HU_DECLARATION")
            return
        if kind not in ("nifti_candidate","gzip_nifti_candidate","dicom_zip_candidate"):
            raise ValueError("Unsupported candidate")
        # Recover publication if process died after rename but before state write.
        if output.exists():
            info=verify_output(case,output,receipt)
            transition(case,"NORMALIZED_REVIEW_PENDING",source_sha256=receipt["source"]["sha256"],normalized=info)
            return
        if work.exists():
            if work.is_symlink(): raise ValueError("Unsafe work directory")
            shutil.rmtree(work)
        root=case.parent.parent
        used=sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())
        if used+WORK_RESERVE>cases.TOTAL_BYTES or shutil.disk_usage(root).free<WORK_RESERVE+cases.RESERVE:
            transition(case,"WAITING_STORAGE")
            return
        work.mkdir(mode=0o700)
        transition(case,"NORMALIZING",source_sha256=receipt["source"]["sha256"])
        # Allowlisted environment: no auth keys or inherited cloud credentials.
        env={"PATH":os.defpath,"HOME":str(work),"TMPDIR":str(work),
             "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
             "PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1"}
        subprocess.run([sys.executable,str(ENGINE),str(src),str(work/"package"),case.name,quantity or ""],
                       cwd=work,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL,timeout=DEADLINE,check=True)
        verify_source(case,receipt)
        package=work/"package"
        info=verify_output(case,package,receipt)
        if "quality" not in info: raise ValueError("New normalization missing R4.1 QC evidence")
        for p in package.iterdir():
            if p.is_symlink() or not p.is_file():
                raise ValueError("Unexpected normalized artifact")
            with p.open("rb") as f: os.fsync(f.fileno())
        cases.syncdir(package)
        package.rename(output)
        cases.syncdir(case)
        transition(case,"NORMALIZED_REVIEW_PENDING",source_sha256=receipt["source"]["sha256"],normalized=info)
    except subprocess.TimeoutExpired:
        transition(case,"NORMALIZATION_FAILED",reason="EXECUTION_TIMEOUT")
    except subprocess.CalledProcessError:
        transition(case,"NORMALIZATION_FAILED",reason="VALIDATION_OR_RESOURCE_FAILURE")
    except (ValueError,KeyError,TypeError,OSError):
        transition(case,"NORMALIZATION_FAILED",reason="INTEGRITY_OR_STORAGE_FAILURE")
    finally:
        if work.is_dir() and not work.is_symlink():
            shutil.rmtree(work,ignore_errors=True)

def dispatch(pending,queued_jobs):
    """Oldest durable request first across all stages, under the existing lock.
    Storage-blocked requests may be bypassed; run at most one nonwaiting task.
    Request file age is used rather than mutable case directory or state age.
    """
    tasks=[(case,None) for case in pending]+list(queued_jobs)
    def key(item):
        case,job=item
        request=(job/"request.json") if job is not None else (case/"receipt.json")
        return (request.stat().st_mtime_ns,case.name,job.name if job is not None else "")
    for case,job in sorted(tasks,key=key):
        if job is not None:
            experiments.run_job(case,job)
            if experiments.job_status(job)["state"]!="WAITING_STORAGE": return
        else:
            if status(case)["state"].startswith("ANATOMY_"):
                anatomy.run_case(case)
            else:
                run_case(case)
            if status(case)["state"] not in ("WAITING_STORAGE","ANATOMY_WAITING_STORAGE"): return

def tick():
    cfg=cases.config()
    if cfg is None or os.getenv("PULMO_RESEARCH_NORMALIZATION")!="1":
        return
    _,_,allowed,root=cfg
    try:
        lock=cases.acquire(root)
    except HTTPException:
        return
    try:
        pending=[]
        queued_jobs=[]
        for uid in sorted(allowed):
            owner=root/uid
            if not owner.is_dir() or owner.is_symlink(): continue
            cases.cleanup_deleted(owner)
            for case in owner.iterdir():
                try:
                    if str(UUID(case.name))!=case.name: continue
                except ValueError:
                    continue
                if case.is_dir() and not case.is_symlink():
                    cases.cleanup_deleted(case/"experiments")
                if case.is_dir() and not case.is_symlink() and (case/"receipt.json").is_file() and status(case)["state"] in ("RECEIVED_UNVALIDATED","NORMALIZING","WAITING_STORAGE"):
                    pending.append(case)
                elif case.is_dir() and not case.is_symlink() and (case/"receipt.json").is_file() and anatomy.enabled() and status(case)["state"] in ("ANATOMY_QUEUED","ANATOMY_RUNNING","ANATOMY_WAITING_STORAGE"):
                    pending.append(case)
                elif case.is_dir() and not case.is_symlink() and experiments.enabled() and status(case)["state"]=="ANATOMY_REVIEW_PENDING":
                    queued_jobs.extend((case,job) for job in experiments.pending(case))
        dispatch(pending,queued_jobs)
    finally:
        os.close(lock)

async def loop(stop):
    while not stop.is_set():
        try:
            await asyncio.to_thread(tick)
        except Exception:
            # Never log patient paths or raw parsing errors.
            print("PulmoSIMU workflow scan failed",flush=True)
        try:
            await asyncio.wait_for(stop.wait(),timeout=5)
        except TimeoutError:
            pass
