"""Release closure: immutable, owner-scoped evidence and bounded explicit recovery."""
import hosted_cases as cases
import hosted_workflow as w
import hosted_experiments as e
import hosted_anatomy_runner as a
import hosted_model

RELEASE="OPS-15"

def evidence(case):
    receipt=w.read(case/"receipt.json")
    w.verify_source(case,receipt)
    state=w.status(case)
    normalized=None
    if state.get("normalized"):
        normalized=w.verify_output(case,case/"normalized",receipt)
        if normalized!=state["normalized"]: raise ValueError("Normalized state mismatch")
    assets=[]
    anatomy=None
    experiments=[]
    if state["state"]=="ANATOMY_REVIEW_PENDING":
        anatomy=e.verified_anatomy(case)
        assets=[entry[0] for entry in e.catalogue(case).values()]
        for job in e.list_jobs(case):
            folder=e.job_dir(case,job["experiment_id"])
            req=e.request_of(folder)
            experiments.append({"state":job,"request":req,
                "publication_sha256":w.sha(folder/"result"/"publication.json") if job["state"]=="RESULT_REVIEW_PENDING" else None})
    return {"schema":"pulmo.case-evidence/1","release":RELEASE,"case_id":case.name,
            "source":receipt["source"],"normalized":normalized,
            "workflow_state":state["state"],"anatomy_request":state.get("anatomy_request"),
            "reconstruction_status":{"reason":state.get("reason"),"progress_stage":state.get("progress_stage"),
                "failed_stage":state.get("failed_stage"),"manual_retries":state.get("manual_retries",0)},
            "anatomy":anatomy,"experiments":experiments,"assets":assets,
            "model":hosted_model.readiness(),"review":"PENDING","clinical_navigation_allowed":False,
            "note":"Inventory and lineage only. Actual source and result files are separate authenticated transfers."}

def retry_anatomy(case,expected):
    state=w.status(case)
    if state["state"]!="ANATOMY_FAILED" or state.get("reason") not in ("EXECUTION_TIMEOUT","PROVIDER_OR_GEOMETRY_FAILURE"):
        cases.fail(409,"RETRY_NOT_AVAILABLE")
    if not a.enabled(): cases.fail(503,"ANATOMY_PROVIDER_NOT_CONFIGURED")
    if (case/"anatomy").exists(): cases.fail(409,"PUBLISHED_ANATOMY_EXISTS")
    req=state["anatomy_request"]
    receipt=w.read(case/"receipt.json")
    w.verify_source(case,receipt)
    info=w.verify_output(case,case/"normalized",receipt)
    if expected!=info["sha256"] or req["normalized_sha256"]!=expected:
        cases.fail(409,"NORMALIZED_HASH_MISMATCH")
    if a.unsuitable_ct(info): cases.fail(422,"CT_INTENSITY_NOT_SUITABLE")
    if req["model_manifest_sha256"]!=hosted_model.readiness()["manifest_sha256"]:
        cases.fail(409,"MODEL_IDENTITY_CHANGED")
    attempts=state.get("manual_retries",0)
    if type(attempts) is not int or not 0<=attempts<2:
        cases.fail(409,"RETRY_LIMIT")
    return w.transition(case,"ANATOMY_QUEUED",source_sha256=receipt["source"]["sha256"],
        normalized=info,anatomy_request=req,manual_retries=attempts+1)

def retry_experiment(case,job_id):
    if not e.enabled(): cases.fail(503,"PHYSIOLOGY_NOT_CONFIGURED")
    job=e.job_dir(case,job_id);state=e.job_status(job)
    if state["state"]!="FAILED" or state.get("reason") not in ("EXECUTION_TIMEOUT","ENGINE_REJECTED_CONFIGURATION_OR_RESOURCE_FAILURE") or (job/"result").exists():
        cases.fail(409,"RETRY_NOT_AVAILABLE")
    attempts=state.get("manual_retries",0)
    if type(attempts) is not int or not 0<=attempts<2: cases.fail(409,"RETRY_LIMIT")
    req=e.request_of(job)
    summary=e.verified_anatomy(case)
    if w.sha(case/"anatomy"/"anatomy-receipt.json")!=req["anatomy_receipt_sha256"] or e.parent_for(case,req["mode"],req["parent_experiment_id"],summary)[1]!=req["parent_sha256"]:
        cases.fail(409,"PARENT_HASH_MISMATCH")
    return e.set_state(job,"QUEUED",mode=req["mode"],manual_retries=attempts+1)
