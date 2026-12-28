"""PulmoSIMU hosted scientific runtime and gated research intake."""
import asyncio
from contextlib import asynccontextmanager
import os
import re
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from hosted_runtime import probe
from hosted_storage import readiness as storage_readiness
import hosted_cases as cases
import hosted_workflow as workflow
import hosted_anatomy_runner as anatomy
import hosted_experiments as experiments
import hosted_model
import hosted_preview
import hosted_release

@asynccontextmanager
async def lifespan(app):
    runtime=await asyncio.to_thread(probe)
    print("PulmoSIMU OPS-02 runtime: "+("READY" if runtime["ready"] else "NOT_READY"),flush=True)
    if not runtime["ready"]:
        raise RuntimeError("Scientific runtime readiness failed")
    storage=await asyncio.to_thread(storage_readiness)
    if os.getenv("PULMO_CASE_MOUNT") and not storage["ready"]:
        raise RuntimeError("Dedicated case storage readiness failed")
    app.state.runtime=runtime
    app.state.storage=storage
    model=await asyncio.to_thread(hosted_model.readiness)
    if os.getenv("PULMO_BUILD_MODEL")=="1" and not model["ready"]:
        raise RuntimeError("Requested CPU model failed integrity verification")
    isolation=await asyncio.to_thread(hosted_model.isolation)
    app.state.model={**model,"isolation":isolation}
    print("PulmoSIMU inference isolation: "+isolation["state"],flush=True)
    print("PulmoSIMU model: "+model["state"],flush=True)
    print("PulmoSIMU storage: "+storage["state"],flush=True)
    stop=asyncio.Event()
    task=asyncio.create_task(workflow.loop(stop))
    try:
        yield
    finally:
        stop.set()
        await task

app=FastAPI(title="PulmoSIMU Computational Service",version="2.5",
    description="Owner-scoped computational respiratory research runtime",
    lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)

@app.middleware("http")
async def hosted_guard(request: Request,call_next):
    path=request.url.path
    read_only=path in ("/","/v1/capabilities") and request.method=="GET"
    case_route=(path=="/v1/cases" and request.method in ("GET","POST")) or (
        request.method=="GET" and re.fullmatch(r"/v1/cases/[a-f0-9-]{36}(?:/preview|/evidence)?",path)) or (
        request.method=="POST" and re.fullmatch(r"/v1/cases/[a-f0-9-]{36}/anatomy(?:/retry)?",path)) or (
        request.method in ("GET","POST") and re.fullmatch(r"/v1/cases/[a-f0-9-]{36}/experiments",path)) or (
        request.method=="GET" and re.fullmatch(r"/v1/cases/[a-f0-9-]{36}/assets(?:/[a-f0-9]{64})?",path))
    case_route=case_route or (request.method=="GET" and re.fullmatch(r"/v1/cases/[a-f0-9-]{36}/network-context/[a-f0-9]{64}",path))
    case_route=case_route or (request.method=="POST" and re.fullmatch(r"/v1/cases/[a-f0-9-]{36}/experiments/[a-f0-9]{64}/retry",path))
    case_route=case_route or (request.method=="DELETE" and re.fullmatch(r"/v1/cases/[a-f0-9-]{36}(?:/experiments/[a-f0-9]{64})?",path))
    if not read_only and not (case_route and cases.config() is not None):
        response=JSONResponse(status_code=503,content={"detail":"Processing disabled or route unavailable","code":"PROCESSING_NOT_ENABLED"})
    elif not getattr(request.app.state,"runtime",{}).get("ready"):
        response=JSONResponse(status_code=503,content={"code":"RUNTIME_NOT_READY"})
    else:
        response=await call_next(request)
    response.headers["Cache-Control"]="no-store"
    return response

allowed=os.getenv("ALLOWED_ORIGIN","https://pulmosimu.vercel.app")
app.add_middleware(CORSMiddleware,allow_origins=[allowed] if allowed.startswith("https://") or allowed.startswith("http://localhost:") else [],
    allow_methods=["GET","POST","DELETE"],allow_headers=["Authorization","Content-Type","X-Pulmo-Research-Attestation","X-Pulmo-CT-Quantity","X-Pulmo-Normalized-Sha256","X-Pulmo-Delete-Confirmation","X-Pulmo-Atlas-Sha256"])

@app.get("/")
async def root(request: Request):
    return {"service":"PulmoSIMU Computational Service","version":"2.5",
        "status":"healthy","runtime_ready":request.app.state.runtime["ready"],"profile":hosted_release.RELEASE,
        "storage":request.app.state.storage,"model":request.app.state.model,
        "research_intake_configured":cases.config() is not None,
        "normalization_configured":workflow.enabled(),
        "anatomy_configured":anatomy.enabled(),
        "physiology_configured":experiments.enabled(),
        "processing_enabled":False,"jobs_active":0,"jobs_total":0}

@app.get("/v1/capabilities")
async def capabilities(request: Request):
    return {**request.app.state.runtime,"profile":hosted_release.RELEASE,"storage":request.app.state.storage,"model":request.app.state.model,
            "physiology_configured":experiments.enabled(),
            "research_intake_configured":cases.config() is not None,
            "normalization_configured":workflow.enabled(),"anatomy_configured":anatomy.enabled(),
            "medical_ingestion_enabled":False,"job_dispatch_enabled":False,
            "research_intake_max_bytes":cases.MAX_BYTES,"release_features":["evidence","bounded_retry","scientific_inspector","reconstruction_preflight","case_experiment_lifecycle","network_context_fastpath","dt08_refinement_review"]}

@app.post("/v1/cases",status_code=201)
async def create_case(request: Request):
    uid,root=await cases.authorized(request)
    receipt=await cases.receive(request,uid,root)
    return {**receipt,"workflow":workflow.status(root/uid/receipt["case_id"])}

@app.get("/v1/cases")
async def list_cases(request: Request):
    uid,root=await cases.authorized(request)
    receipts=await asyncio.to_thread(cases.list_receipts,root,uid)
    return {"cases":[{**r,"workflow":workflow.status(root/uid/r["case_id"])} for r in receipts]}

@app.get("/v1/cases/{case_id}")
async def get_case(case_id: str,request: Request):
    uid,root=await cases.authorized(request)
    receipt=await asyncio.to_thread(cases.read_receipt,root,uid,case_id)
    return {**receipt,"workflow":workflow.status(root/uid/case_id)}

def confirmed_delete(request,identity):
    if request.headers.get("content-length","0")!="0" or request.headers.get("transfer-encoding"):
        cases.fail(400,"NO_BODY_EXPECTED")
    if request.headers.get("x-pulmo-delete-confirmation")!=identity:
        cases.fail(400,"EXPLICIT_DELETE_CONFIRMATION_REQUIRED")

@app.delete("/v1/cases/{case_id}")
async def delete_case(case_id: str,request: Request):
    uid,root=await cases.authorized(request)
    confirmed_delete(request,"case:"+case_id)
    def claim():
        lock=cases.acquire(root)
        try:
            return cases.delete_case(root,uid,case_id)
        except (ValueError,KeyError,TypeError,OSError):
            cases.fail(409,"DELETE_INTEGRITY_FAILURE")
        finally:
            os.close(lock)
    return await asyncio.to_thread(claim)

@app.get("/v1/cases/{case_id}/preview")
async def preview_case(case_id: str,request: Request):
    uid,root=await cases.authorized(request)
    receipt=await asyncio.to_thread(cases.read_receipt,root,uid,case_id)
    expected=request.headers.get("x-pulmo-normalized-sha256","")
    if not re.fullmatch(r"[0-9a-f]{64}",expected): cases.fail(400,"NORMALIZED_HASH_REQUIRED")
    try:
        params=request.query_params
        raw=params.get("indices")
        if raw is not None and not re.fullmatch(r"[0-9]{1,4},[0-9]{1,4},[0-9]{1,4}",raw): raise ValueError("Invalid indices")
        indices=None if raw is None else [int(v) for v in raw.split(",")]
        mask_id=params.get("mask")
        center_raw=params.get("wc","-600");width_raw=params.get("ww","1500")
        if not re.fullmatch(r"-?[0-9]{1,4}",center_raw) or not re.fullmatch(r"[0-9]{1,4}",width_raw): raise ValueError("Invalid window")
        center,width=int(center_raw),int(width_raw)
        def build_preview():
            mask_path=mask_meta=None
            if mask_id:
                mask_path,mask_meta=experiments.asset(root/uid/case_id,mask_id)
                if mask_meta.get("group")!="anatomy" or mask_meta.get("name") not in {"airway.nii.gz","atlas/artery-mask.nii.gz","atlas/vein-mask.nii.gz","regions/artery/mask.nii.gz","regions/vein/mask.nii.gz","lung-model/lobes.nii.gz"}: raise ValueError("Unsupported mask")
                mask_meta={k:mask_meta[k] for k in ("asset_id","name","sha256")}
            return hosted_preview.build(root/uid/case_id,receipt,expected,indices,mask_path,mask_meta,center,width)
        return await asyncio.to_thread(build_preview)
    except (ValueError,KeyError,TypeError,OSError):
        cases.fail(409,"NORMALIZED_PREVIEW_UNAVAILABLE")

@app.post("/v1/cases/{case_id}/anatomy",status_code=202)
async def authorize_anatomy(case_id: str,request: Request):
    uid,root=await cases.authorized(request)
    if not anatomy.enabled():
        cases.fail(503,"ANATOMY_PROVIDER_NOT_CONFIGURED")
    if request.headers.get("content-length","0")!="0" or request.headers.get("transfer-encoding"):
        cases.fail(400,"NO_BODY_EXPECTED")
    def claim():
        lock=cases.acquire(root)
        try:
            cases.read_receipt(root,uid,case_id)
            return anatomy.approval(root/uid/case_id,request.headers.get("x-pulmo-normalized-sha256"))
        finally:
            os.close(lock)
    return await asyncio.to_thread(claim)

async def owned_case(request,case_id):
    uid,root=await cases.authorized(request)
    await asyncio.to_thread(cases.read_receipt,root,uid,case_id)
    return root,root/uid/case_id

@app.get("/v1/cases/{case_id}/evidence")
async def case_evidence(case_id: str,request: Request):
    _,case=await owned_case(request,case_id)
    try:
        return await asyncio.to_thread(hosted_release.evidence,case)
    except (ValueError,KeyError,TypeError,OSError):
        cases.fail(409,"EVIDENCE_INTEGRITY_FAILURE")

@app.post("/v1/cases/{case_id}/anatomy/retry",status_code=202)
async def retry_anatomy(case_id: str,request: Request):
    root,case=await owned_case(request,case_id)
    if request.headers.get("content-length","0")!="0" or request.headers.get("transfer-encoding"):
        cases.fail(400,"NO_BODY_EXPECTED")
    expected=request.headers.get("x-pulmo-normalized-sha256","")
    def claim():
        lock=cases.acquire(root)
        try:
            cases.read_receipt(root,case.parent.name,case.name)
            return hosted_release.retry_anatomy(case,expected)
        except (ValueError,KeyError,TypeError,OSError):
            cases.fail(409,"RETRY_INTEGRITY_FAILURE")
        finally:
            os.close(lock)
    return await asyncio.to_thread(claim)

@app.delete("/v1/cases/{case_id}/experiments/{job_id}")
async def delete_experiment(case_id: str,job_id: str,request: Request):
    uid,root=await cases.authorized(request)
    confirmed_delete(request,"experiment:"+job_id)
    def claim():
        lock=cases.acquire(root)
        try:
            cases.read_receipt(root,uid,case_id)
            return experiments.delete_experiment(root/uid/case_id,job_id)
        except (ValueError,KeyError,TypeError,OSError):
            cases.fail(409,"DELETE_INTEGRITY_FAILURE")
        finally:
            os.close(lock)
    return await asyncio.to_thread(claim)

@app.post("/v1/cases/{case_id}/experiments/{job_id}/retry",status_code=202)
async def retry_experiment(case_id: str,job_id: str,request: Request):
    root,case=await owned_case(request,case_id)
    if request.headers.get("content-length","0")!="0" or request.headers.get("transfer-encoding"):
        cases.fail(400,"NO_BODY_EXPECTED")
    def claim():
        lock=cases.acquire(root)
        try:
            cases.read_receipt(root,case.parent.name,case.name)
            return hosted_release.retry_experiment(case,job_id)
        except (ValueError,KeyError,TypeError,OSError):
            cases.fail(409,"RETRY_INTEGRITY_FAILURE")
        finally:
            os.close(lock)
    return await asyncio.to_thread(claim)

@app.post("/v1/cases/{case_id}/experiments",status_code=202)
async def create_experiment(case_id: str,request: Request):
    root,case=await owned_case(request,case_id)
    if not experiments.enabled(): cases.fail(503,"PHYSIOLOGY_NOT_CONFIGURED")
    if request.headers.get("content-type","").split(";")[0].strip()!="application/json":
        cases.fail(415,"JSON_REQUIRED")
    import json
    data=bytearray()
    try:
        async with asyncio.timeout(10):
            async for chunk in request.stream():
                if len(data)+len(chunk)>experiments.MAX_REQUEST: cases.fail(413,"EXPERIMENT_REQUEST_BUDGET")
                data.extend(chunk)
        value=json.loads(data)
    except (ValueError,RecursionError):
        cases.fail(400,"INVALID_EXPERIMENT_JSON")
    except TimeoutError:
        cases.fail(408,"REQUEST_TIMEOUT")
    def claim():
        lock=cases.acquire(root)
        try:
            cases.read_receipt(root,case.parent.name,case.name)
            return experiments.queue(case,value,include_disposition=True)
        finally:
            os.close(lock)
    return await asyncio.to_thread(claim)

@app.get("/v1/cases/{case_id}/experiments")
async def list_experiments(case_id: str,request: Request):
    _,case=await owned_case(request,case_id)
    try:
        return {"experiments":await asyncio.to_thread(experiments.list_jobs,case)}
    except (ValueError,TypeError,KeyError,OSError):
        cases.fail(409,"EXPERIMENT_INTEGRITY_FAILURE")

@app.get("/v1/cases/{case_id}/assets")
async def list_assets(case_id: str,request: Request):
    _,case=await owned_case(request,case_id)
    def get():
        try:
            return {"assets":[entry[0] for entry in experiments.catalogue(case).values()]}
        except (ValueError,KeyError,OSError):
            cases.fail(409,"ASSET_INTEGRITY_FAILURE")
    return await asyncio.to_thread(get)

@app.get("/v1/cases/{case_id}/assets/{asset_id}")
async def download_asset(case_id: str,asset_id: str,request: Request):
    _,case=await owned_case(request,case_id)
    def get():
        try:
            return experiments.asset(case,asset_id)
        except (ValueError,KeyError,OSError):
            cases.fail(409,"ASSET_INTEGRITY_FAILURE")
    path,meta=await asyncio.to_thread(get)
    return FileResponse(path,media_type="application/octet-stream",filename=path.name,
        headers={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff","X-Pulmo-Asset-Sha256":meta["sha256"]})

@app.get("/v1/cases/{case_id}/network-context/{asset_id}")
async def download_network_context(case_id: str,asset_id: str,request: Request):
    _,case=await owned_case(request,case_id)
    def get():
        try:
            return experiments.network_context_asset(case,asset_id,request.headers.get("X-Pulmo-Atlas-Sha256"))
        except (ValueError,TypeError,KeyError,OSError):
            cases.fail(409,"ASSET_INTEGRITY_FAILURE")
    path,meta=await asyncio.to_thread(get)
    return FileResponse(path,media_type="application/octet-stream",filename=path.name,
        headers={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff","X-Pulmo-Asset-Sha256":meta["sha256"]})

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="0.0.0.0",port=int(os.getenv("PORT","8001")))


