"""Gated single-case hosted airway inference. Model provider is separately provisioned."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import tempfile
from fastapi import HTTPException
import hosted_cases as cases
import hosted_model

VERSION="2.13.0"
TASK="lung_vessels"
LUNG_MODEL={"provider":"TotalSegmentator","version":"2.13.0","task":"total","dataset_id":297,"inference_resolution_mm":3.0}
LUNG_FILES=("lobes.nii.gz","left-lung.nii.gz","right-lung.nii.gz","whole-lung.nii.gz","overlay.json")
ATLAS_PROFILE={"version":"R4.3-R4.6/1","territories":"terminal-euclidean-with-unresolved","network":"native-bounded-skeleton","surface":"native-lewiner-0.5"}
ATLAS_SOURCES={"airway":"airway.nii.gz","lobes":"lung-model/lobes.nii.gz","artery":"atlas/artery-mask.nii.gz","vein":"atlas/vein-mask.nii.gz"}
ATLAS_TIMEOUT=900
ENGINE=Path(__file__).resolve().with_name("hosted_anatomy.py")
WORK_RESERVE=1536*1024**2
INFERENCE_TIMEOUT=3600
GEOMETRY_TIMEOUT=300

def workflow():
    import hosted_workflow
    return hosted_workflow

def provider():
    if os.getenv("PULMO_RESEARCH_ANATOMY")!="1":
        return None
    # Paths refer to a trusted pre-provisioned environment, never user input.
    try:
        python=Path(os.environ["PULMO_MODEL_PYTHON"])
        home=Path(os.environ["PULMO_MODEL_HOME"])
        cli=python.parent/"TotalSegmentator"
        if not python.is_absolute() or not home.is_absolute() or not python.is_file() or not os.access(python,os.X_OK) or not cli.is_file() or not os.access(cli,os.X_OK) or not home.is_dir():
            return None
        if python!=hosted_model.PYTHON or home!=hosted_model.WEIGHTS or not hosted_model.readiness()["ready"]:
            return None
        if os.getenv("PULMO_MODEL_OFFLINE_ATTESTED")!="1" or not hosted_model.isolation()["ready"]:
            return None
        return python,cli,home
    except (KeyError,OSError):
        return None

def enabled():
    return workflow().enabled() and provider() is not None

def view(case):
    return workflow().status(case)

def unsuitable_ct(info):
    # Reject a small nonnegative label-like intensity range, not merely an
    # anisotropic or otherwise flagged scan. This is not clinical CT validation.
    lo,hi=info["intensity_range"]
    return 0<=lo<=hi<=16

def approval(case,expected):
    w=workflow()
    if not enabled():
        cases.fail(503,"ANATOMY_PROVIDER_NOT_CONFIGURED")
    if not expected or not re.fullmatch(r"[0-9a-f]{64}",expected):
        cases.fail(400,"NORMALIZED_HASH_REQUIRED")
    current=w.status(case)
    if current["state"] not in ("NORMALIZED_REVIEW_PENDING","ANATOMY_QUEUED"):
        cases.fail(409,"NORMALIZED_REVIEW_REQUIRED")
    receipt=w.read(case/"receipt.json")
    w.verify_source(case,receipt)
    info=w.verify_output(case,case/"normalized",receipt)
    if info["sha256"]!=expected:
        cases.fail(409,"NORMALIZED_HASH_MISMATCH")
    if unsuitable_ct(info):
        cases.fail(422,"CT_INTENSITY_NOT_SUITABLE")
    if current["state"]=="ANATOMY_QUEUED":
        if current.get("normalized",{}).get("sha256")!=expected:
            cases.fail(409,"NORMALIZED_HASH_MISMATCH")
        return current
    return w.transition(case,"ANATOMY_QUEUED",source_sha256=receipt["source"]["sha256"],
        normalized=info,anatomy_request={"normalized_sha256":expected,"provider":"TotalSegmentator",
        "version":VERSION,"task":TASK,"model_manifest_sha256":hosted_model.readiness()["manifest_sha256"],"scope":"airway_lung_vascular_atlas","lung_model":LUNG_MODEL,"atlas_profile":ATLAS_PROFILE,"review":"RESEARCH_PROCESSING_AUTHORIZED"})

def run_group(args,env,cwd,timeout):
    # Drain stderr continuously, retaining only a bounded tail in memory.
    # Never expose exception messages or source paths from research inputs.
    tail=bytearray()
    def drain(stream):
        while True:
            data=stream.read(4096)
            if not data:
                return
            tail.extend(data)
            if len(tail)>16384:
                del tail[:-16384]

    with subprocess.Popen(args,cwd=cwd,env=env,start_new_session=True,stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL,stderr=subprocess.PIPE) as p:
        reader=threading.Thread(target=drain,args=(p.stderr,),daemon=True)
        reader.start()
        try:
            rc=p.wait(timeout=timeout)
            if rc:
                try:
                    os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
        except BaseException:
            try:
                os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            raise
        finally:
            reader.join(timeout=5)
        if rc:
            worker=Path(args[1]).name
            lines=bytes(tail).decode("utf-8",errors="replace").splitlines()
            exceptions=[m.group(1) for line in lines
                        if (m:=re.match(r"^([A-Za-z][A-Za-z0-9_.]{0,79}(?:Error|Exception|Exit))(?::|$)",line))]
            error=exceptions[-1] if exceptions else "unclassified"
            frames=[m.group(1)+":"+m.group(2) for line in lines
                    if (m:=re.match(r'^\s*File "[^"]*/([A-Za-z0-9_]+\.py)", line ([0-9]{1,6}), in ',line))]
            # File basenames are code modules only; never include the full path.
            location=",".join(frames[-4:]) or "unavailable"
            print(f"PulmoSIMU worker failure: worker={worker} exit={rc} exception={error} frames={location}",flush=True)
            raise subprocess.CalledProcessError(rc,args)

def inventory(folder):
    w=workflow()
    result={}
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise ValueError("Unexpected symlink")
        if p.is_file() and p.name!="anatomy-receipt.json":
            result[p.relative_to(folder).as_posix()]={"bytes":p.stat().st_size,"sha256":w.sha(p)}
    if not result or len(result)>128 or sum(v["bytes"] for v in result.values())>WORK_RESERVE:
        raise ValueError("Anatomy package budget")
    return result

def verify_frames(frames,ct_hash,mask_hash):
    if frames["schema"]!="pulmo.provider-mask-frames/1" or frames["ct_sha256"]!=ct_hash:
        raise ValueError("Provider frame lineage mismatch")
    airway=frames["masks"]["lung_airways.nii.gz"]
    if airway["state"]!="VERIFIED" or airway["canonical_sha256"]!=mask_hash:
        raise ValueError("Provider airway frame identity mismatch")
    for record in frames["masks"].values():
        if record["state"]=="VERIFIED":
            if record["voxel_values_unchanged"] is not True or record["resampled"] is not False:
                raise ValueError("Provider mask values changed")
            if any(not re.fullmatch(r"[0-9a-f]{64}",record[k]) for k in ("raw_sha256","canonical_sha256")):
                raise ValueError("Invalid provider mask digest")
            if not record["metadata_canonicalized"] and record["raw_sha256"]!=record["canonical_sha256"]:
                raise ValueError("Unexpected provider mask change")
        elif record["state"] not in ("UNAVAILABLE","REJECTED_FRAME_OR_LABELS"):
            raise ValueError("Unknown provider frame state")

def verify_package(folder,expected):
    w=workflow()
    r=w.read(folder/"anatomy-receipt.json")
    if r["schema"]!="pulmo.hosted-anatomy/1" or r["request"]!=expected or r["assets"]!=inventory(folder):
        raise ValueError("Anatomy package mismatch")
    g=w.read(folder/"geometry.json")
    if g["ct_sha256"]!=expected["normalized_sha256"] or g["mask_sha256"]!=r["assets"]["airway.nii.gz"]["sha256"]:
        raise ValueError("Geometry identity mismatch")
    if "provider_mask_frames" in g:
        verify_frames(g["provider_mask_frames"],g["ct_sha256"],g["mask_sha256"])
    evidence=g.get("pulmonary_evidence",{"state":"LEGACY_NOT_AVAILABLE"})
    if evidence.get("state")=="REVIEW_PENDING":
        qpath="pulmonary-evidence/quality.json"
        q=w.read(folder/qpath)
        if q["schema"]!="pulmo.pulmonary-mask-evidence/1" or q["ct_sha256"]!=g["ct_sha256"] or q["airway_mask_sha256"]!=g["mask_sha256"] or evidence["quality_sha256"]!=r["assets"][qpath]["sha256"] or q["review"]!="PENDING" or q["clinical_validation"] is not False or q["clinical_navigation_allowed"] is not False or q["airway"]["foreground_voxels"]!=g["foreground_voxels"] or q["source_shape"]!=g["source_shape"] or evidence["candidate_state"]!=q["lung_field_candidate"]["state"]:
            raise ValueError("Pulmonary evidence identity mismatch")
        candidate=q["lung_candidate_asset"]
        if candidate is not None:
            if candidate["name"]!="lung-field-candidate.nii.gz" or r["assets"]["pulmonary-evidence/"+candidate["name"]]!= {"sha256":candidate["sha256"],"bytes":candidate["bytes"]} or q["lung_field_candidate"]["foreground_voxels"]<=0:
                raise ValueError("Lung candidate identity mismatch")
        elif q["lung_field_candidate"]["foreground_voxels"]!=0 or "pulmonary-evidence/lung-field-candidate.nii.gz" in r["assets"]:
            raise ValueError("Lung candidate missing")
    elif evidence.get("state") not in ("BLOCKED","LEGACY_NOT_AVAILABLE"):
        raise ValueError("Unknown pulmonary evidence state")
    summary={"structure":"airway_lumen","assets":r["assets"],"branches":g["branches"],"domain":g["domain"],
            "review":"PENDING","solver_ready":False}
    # Model scope and published evidence must agree exactly with the authorization.
    if "lung_model" in expected:
        if expected["lung_model"]!=LUNG_MODEL:raise ValueError("Unexpected lung model request")
        path="lung-model/quality.json";q=w.read(folder/path)
        if q["schema"]!="pulmo.lung-model-evidence/1" or q["model"]!=LUNG_MODEL or q["ct_sha256"]!=g["ct_sha256"] or q["model_manifest_sha256"]!=expected["model_manifest_sha256"] or q["review"]!="PENDING" or q["clinical_validation"] is not False or q["clinical_navigation_allowed"] is not False:
            raise ValueError("Lung model lineage mismatch")
        if q["state"] in ("MODEL_LABELS_REVIEW_PENDING","INCOMPLETE_LABELS_REVIEW","NO_MODEL_LABELS"):
            if set(q["assets"])!=set(LUNG_FILES) or q["source_shape"]!=g["source_shape"]:
                raise ValueError("Lung model package mismatch")
            for name,meta in q["assets"].items():
                if r["assets"].get("lung-model/"+name)!=meta:raise ValueError("Lung model asset mismatch")
            if q["model_label_sha256"]!=q["assets"]["lobes.nii.gz"]["sha256"] or q["candidate_sha256"]!=(r["assets"].get("pulmonary-evidence/lung-field-candidate.nii.gz") or {}).get("sha256"):
                raise ValueError("Lung model comparison identity mismatch")
            ov=w.read(folder/"lung-model"/"overlay.json")
            if ov["schema"]!="pulmo.lung-model-overlay/1" or ov["ct_sha256"]!=q["ct_sha256"] or ov["label_sha256"]!=q["model_label_sha256"] or ov["display_only"] is not True:
                raise ValueError("Lung overlay lineage mismatch")
        elif q["state"]=="BLOCKED":
            if q["assets"] or any(n.startswith("lung-model/") and n!=path for n in r["assets"]):
                raise ValueError("Blocked lung model contains unreviewable assets")
        else:raise ValueError("Unknown lung model state")
        summary["lung_model"]={"state":q["state"],"quality_sha256":r["assets"][path]["sha256"]}
    elif any(n.startswith("lung-model/") for n in r["assets"]):
        raise ValueError("Unrequested model outputs")
    if "atlas_profile" in expected:
        if expected["atlas_profile"]!=ATLAS_PROFILE:raise ValueError("Unexpected atlas request")
        path="atlas/quality.json";q=w.read(folder/path)
        if q["schema"]!="pulmo.computational-atlas/1" or q["profile"]!=ATLAS_PROFILE or q["ct_sha256"]!=g["ct_sha256"] or q["model_manifest_sha256"]!=expected["model_manifest_sha256"] or q["review"]!="PENDING" or q["clinical_validation"] is not False or q["clinical_navigation_allowed"] is not False:
            raise ValueError("Atlas lineage mismatch")
        actual={k:v for k,v in r["assets"].items() if k.startswith("atlas/") and k!=path}
        if q["assets"]!=actual:raise ValueError("Atlas inventory mismatch")
        if q["state"] in ("REVIEW_PENDING","PARTIAL_REVIEW_PENDING"):
            if q["source_shape"]!=g["source_shape"] or set(q["sources"])!=set(ATLAS_SOURCES) or set(q["stages"])!={"R4.3","R4.4","R4.5","R4.6"}:raise ValueError("Atlas source contract mismatch")
            for name,source in q["sources"].items():
                if source["state"]=="AVAILABLE":
                    if source["path"]!=ATLAS_SOURCES[name] or r["assets"].get(source["path"],{}).get("sha256")!=source["sha256"]:raise ValueError("Atlas source identity mismatch")
                    if name in ("artery","vein"):
                        regional=r["assets"].get("regions/"+name+"/mask.nii.gz")
                        if regional and regional["sha256"]!=source["sha256"]:raise ValueError("Regional mask identity mismatch")
                elif source["state"]!="BLOCKED" or (name in ("artery","vein") and ATLAS_SOURCES[name] in r["assets"]):raise ValueError("Atlas source status mismatch")
            for name,schema in (("network-graph.json","pulmo.atlas-networks/1"),("territories.json","pulmo.atlas-territories/1"),("vascular.json","pulmo.atlas-vascular/1"),("surfaces/quality.json","pulmo.atlas-surfaces/1")):
                if "atlas/"+name not in actual:raise ValueError("Atlas stage missing")
                # Avoid re-parsing potentially large network JSON on every asset fetch.
                # Its integrity is already checked against the immutable inventory.
                if name=="network-graph.json":continue
                d=w.read(folder/"atlas"/name)
                if d["schema"]!=schema or d["ct_sha256"]!=q["ct_sha256"] or d["clinical_navigation_allowed"] is not False:raise ValueError("Atlas stage lineage mismatch")
            if "atlas/morphometry-quality.json" in actual:
                m=w.read(folder/"atlas"/"morphometry-quality.json")
                if m.get("schema")!="pulmo.atlas-morphometry/1" or m.get("ct_sha256")!=q["ct_sha256"] or m.get("source_hashes")!={k:v.get("sha256") for k,v in q["sources"].items()} or m.get("review")!="PENDING" or m.get("clinical_validation") is not False or m.get("clinical_navigation_allowed") is not False:raise ValueError("Morphometry lineage mismatch")
            if "atlas/hydraulic-quality.json" in actual:
                h=w.read(folder/"atlas"/"hydraulic-quality.json")
                if h.get("schema")!="pulmo.atlas-hydraulic-quality/1" or h.get("ct_sha256")!=q["ct_sha256"] or h.get("graph_sha256")!=actual["atlas/network-graph.json"]["sha256"] or h.get("source_hashes")!={k:v.get("sha256") for k,v in q["sources"].items()} or h.get("state") not in ("REVIEW_PENDING","BLOCKED") or h.get("review")!="PENDING" or h.get("clinical_validation") is not False or h.get("clinical_navigation_allowed") is not False:raise ValueError("Hydraulic lineage mismatch")
            if q["stages"]["R4.5"]["cross_network_connectivity_inferred"] is not False or q["stages"]["R4.6"]["print_certified"] is not False:raise ValueError("Invalid atlas safety claims")
            if q["stages"]["R4.6"]["glb"] is not None and "atlas/surfaces/atlas.glb" not in actual:raise ValueError("Atlas GLB missing")
            display=q["stages"]["R4.6"].get("display_glb")
            if display is not None and (display!="atlas-display.glb" or "atlas/surfaces/"+display not in actual or d.get("display_only") is not True or d.get("display_glb")!=display):raise ValueError("Display atlas contract mismatch")
        elif q["state"]=="BLOCKED":
            if actual:raise ValueError("Blocked atlas published assets")
        else:raise ValueError("Unknown atlas state")
        summary["atlas"]={"state":q["state"],"quality_sha256":r["assets"][path]["sha256"]}
    elif any(k.startswith("atlas/") for k in r["assets"]):raise ValueError("Unrequested atlas outputs")
    # Preserve the exact summary contract for already-published legacy cases.
    if "pulmonary_evidence" in g:summary["pulmonary_evidence"]=evidence
    return summary

def run_case(case):
    w=workflow()
    state=w.status(case)
    if state["state"] not in ("ANATOMY_QUEUED","ANATOMY_RUNNING","ANATOMY_WAITING_STORAGE"):
        return
    p=provider()
    if p is None:
        return
    work=case/".anatomy-work"
    out=case/"anatomy"
    keep={"source_sha256":state["source_sha256"],"normalized":state["normalized"],"anatomy_request":state["anatomy_request"],"manual_retries":state.get("manual_retries",0)}
    request=keep["anatomy_request"]
    ipc_dir=None
    stage="PREFLIGHT"
    def advance(value):
        nonlocal stage
        stage=value
        w.transition(case,"ANATOMY_RUNNING",**keep,progress_stage=stage)
    try:
        receipt=w.read(case/"receipt.json")
        w.verify_source(case,receipt)
        info=w.verify_output(case,case/"normalized",receipt)
        if info["sha256"]!=request["normalized_sha256"]:
            raise ValueError("Normalized input changed")
        if out.exists():
            w.transition(case,"ANATOMY_REVIEW_PENDING",**keep,anatomy=verify_package(out,request))
            return
        if unsuitable_ct(info):
            w.transition(case,"ANATOMY_FAILED",**keep,reason="CT_INTENSITY_NOT_SUITABLE",failed_stage=stage)
            return
        if work.exists():
            if work.is_symlink(): raise ValueError("Unsafe work directory")
            shutil.rmtree(work)
        root=case.parent.parent
        used=sum(x.stat().st_size for x in root.rglob("*") if x.is_file() and not x.is_symlink())
        if used+WORK_RESERVE>cases.TOTAL_BYTES or shutil.disk_usage(root).free<WORK_RESERVE+cases.RESERVE:
            w.transition(case,"ANATOMY_WAITING_STORAGE",**keep)
            return
        work.mkdir(mode=0o700)
        advance("INFERENCE")
        python,cli,home=p
        if request.get("model_manifest_sha256")!=hosted_model.readiness()["manifest_sha256"]:
            raise ValueError("Model identity changed")
        job_home=work/"model-config"
        job_home.mkdir(mode=0o700)
        (job_home/"nnunet").symlink_to(home/"nnunet",target_is_directory=True)
        (job_home/"config.json").write_text(json.dumps({"send_usage_stats":False,"statistics_disclaimer_shown":True,"prediction_counter":0,"totalseg_id":"local-research"}))
        # Unix-domain socket paths are limited to 107 bytes on Linux.
        # A private short alias keeps temporary files on the case volume.
        ipc_dir=Path(tempfile.mkdtemp(prefix="pulmo-ipc-",dir="/tmp"))
        short_work=ipc_dir/"w"
        short_work.symlink_to(work.resolve(),target_is_directory=True)
        env={"PATH":str(python.parent)+":"+os.defpath,"HOME":str(work),"TMPDIR":str(short_work),
             "TOTALSEG_HOME_DIR":str(job_home),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1",
             "MKL_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1"}
        ct=case/"normalized"/"source.nii"
        # Verify provider version in its own environment. No model installation during requests.
        run_group([str(python),"/app/model_infer.py",str(ct),str(work/"inference")],env,work,INFERENCE_TIMEOUT)
        mask=work/"inference"/"lung_airways.nii.gz"
        if not mask.is_file() or mask.is_symlink() or not 0<mask.stat().st_size<=512*1024**2:
            raise ValueError("Airway prediction unavailable")
        advance("MASK_FRAME_VALIDATION")
        mask_hash=w.sha(mask)
        frames=w.read(work/"inference"/"provider-mask-frames.json")
        verify_frames(frames,request["normalized_sha256"],mask_hash)
        advance("GEOMETRY")
        # The CPU geometry environment is independent of the optional inference environment.
        run_group([sys.executable,str(ENGINE),str(ct),str(mask),str(work/"package")],env,work,GEOMETRY_TIMEOUT)
        advance("REGIONAL_GEOMETRY")
        # Regional outputs are supplementary; preserve the airway package if a
        # bounded optional region job fails. No extra provider invocation.
        region_out=work/"package"/"regions"
        try:
            run_group([sys.executable,"/app/hosted_regions.py",str(ct),str(work/"inference"),str(region_out)],env,work,GEOMETRY_TIMEOUT)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if region_out.is_dir(): shutil.rmtree(region_out)
            region_out.mkdir()
            w.atomic(region_out/"index.json",{"schema":"pulmo.regional-index/1","ct_sha256":request["normalized_sha256"],"state":"BLOCKED","reason":"REGIONAL_WORKER_FAILURE","regions":{},"review":"PENDING","clinical_navigation_allowed":False})
        # A newly authorized lung model is independent of the airway output.
        # Preserve an explicit blocked report on failure, never a heuristic substitute.
        lung_dir=work/"package"/"lung-model"
        def block_lung(reason):
            if lung_dir.is_dir():shutil.rmtree(lung_dir)
            lung_dir.mkdir()
            w.atomic(lung_dir/"quality.json",{"schema":"pulmo.lung-model-evidence/1","model":LUNG_MODEL,
                "state":"BLOCKED","reason":reason,"ct_sha256":request["normalized_sha256"],
                "model_manifest_sha256":request["model_manifest_sha256"],"review":"PENDING",
                "clinical_validation":False,"clinical_navigation_allowed":False,"assets":{}})
        if "lung_model" in request:
            if request["lung_model"]!=LUNG_MODEL:raise ValueError("Model request changed")
            advance("LUNG_MODEL")
            labels=work/"lung-only.nii.gz"
            candidate=work/"package"/"pulmonary-evidence"/"lung-field-candidate.nii.gz"
            try:
                run_group([str(python),"/app/model_infer.py","--lung-model",str(ct),str(labels)],env,work,INFERENCE_TIMEOUT)
                if labels.is_symlink() or not labels.is_file() or not 0<labels.stat().st_size<=128*1024**2:
                    raise ValueError("Provider lung labels unavailable")
                lh=w.sha(labels)
                run_group([sys.executable,"/app/experimental/anatomy/lung_model_evidence.py",str(ct),str(labels),
                    str(candidate) if candidate.is_file() else "-",str(lung_dir),request["model_manifest_sha256"]],env,work,GEOMETRY_TIMEOUT)
                if w.sha(labels)!=lh or w.sha(lung_dir/"lobes.nii.gz")!=lh:
                    raise ValueError("Provider lung labels changed")
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired,ValueError,OSError):
                block_lung("LUNG_PROVIDER_OR_VALIDATION_FAILURE")
        # A supplementary package may not consume the reserved airway budget.
        if sum(x.stat().st_size for x in (work/"package").rglob("*") if x.is_file())>WORK_RESERVE or sum(1 for x in (work/"package").rglob("*") if x.is_file())>128:
            shutil.rmtree(region_out)
            region_out.mkdir()
            w.atomic(region_out/"index.json",{"schema":"pulmo.regional-index/1","ct_sha256":request["normalized_sha256"],"state":"BLOCKED","reason":"PACKAGE_BUDGET","regions":{},"review":"PENDING","clinical_navigation_allowed":False})
        if "lung_model" in request and (sum(x.stat().st_size for x in (work/"package").rglob("*") if x.is_file())>WORK_RESERVE or sum(1 for x in (work/"package").rglob("*") if x.is_file())>128):
            block_lung("PACKAGE_BUDGET")
        if "atlas_profile" in request:
            if request["atlas_profile"]!=ATLAS_PROFILE:raise ValueError("Atlas profile changed")
            atlas=work/"package"/"atlas"
            def block_atlas(reason):
                if atlas.is_dir():shutil.rmtree(atlas)
                atlas.mkdir()
                w.atomic(atlas/"quality.json",{"schema":"pulmo.computational-atlas/1","profile":ATLAS_PROFILE,
                    "state":"BLOCKED","reason":reason,"ct_sha256":request["normalized_sha256"],
                    "model_manifest_sha256":request["model_manifest_sha256"],"review":"PENDING",
                    "clinical_validation":False,"clinical_navigation_allowed":False,"assets":{}})
            advance("COMPUTATIONAL_ATLAS")
            try:
                run_group([sys.executable,"/app/experimental/anatomy/atlas_pipeline.py",str(ct),str(work/"package"),str(work/"inference"),request["model_manifest_sha256"]],{**env,"PULMO_R5_DISPLAY":os.environ.get("PULMO_R5_DISPLAY","0")},work,ATLAS_TIMEOUT)
                if sum(x.stat().st_size for x in (work/"package").rglob("*") if x.is_file())>WORK_RESERVE or sum(1 for x in (work/"package").rglob("*") if x.is_file())>128:
                    block_atlas("PACKAGE_BUDGET")
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired,ValueError,OSError):
                block_atlas("ATLAS_WORKER_OR_RESOURCE_FAILURE")
        advance("PUBLICATION_VALIDATION")
        w.verify_source(case,receipt)
        if w.verify_output(case,case/"normalized",receipt)["sha256"]!=request["normalized_sha256"] or w.sha(mask)!=mask_hash:
            raise ValueError("Input changed during anatomy")
        package=work/"package"
        if w.sha(package/"airway.nii.gz")!=mask_hash:
            raise ValueError("Published mask differs from provider output")
        geometry=w.read(package/"geometry.json")
        geometry["provider_mask_frames"]=frames
        w.atomic(package/"geometry.json",geometry)
        w.atomic(package/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":request,"assets":inventory(package)})
        summary=verify_package(package,request)
        for x in package.rglob("*"):
            if x.is_file():
                with x.open("rb") as stream: os.fsync(stream.fileno())
        for directory in sorted((x for x in package.rglob("*") if x.is_dir()),key=lambda x:len(x.parts),reverse=True):
            cases.syncdir(directory)
        cases.syncdir(package)
        package.rename(out)
        cases.syncdir(case)
        w.transition(case,"ANATOMY_REVIEW_PENDING",**keep,anatomy=summary)
    except subprocess.TimeoutExpired:
        w.transition(case,"ANATOMY_FAILED",**keep,reason="EXECUTION_TIMEOUT",failed_stage=stage)
    except subprocess.CalledProcessError:
        w.transition(case,"ANATOMY_FAILED",**keep,reason="PROVIDER_OR_GEOMETRY_FAILURE",failed_stage=stage)
    except (ValueError,KeyError,TypeError,OSError):
        w.transition(case,"ANATOMY_FAILED",**keep,reason="INTEGRITY_OR_STORAGE_FAILURE",failed_stage=stage)
    finally:
        if ipc_dir is not None:
            shutil.rmtree(ipc_dir,ignore_errors=True)
        if work.is_dir() and not work.is_symlink():
            shutil.rmtree(work,ignore_errors=True)



