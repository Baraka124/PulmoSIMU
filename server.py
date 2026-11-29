"""PulmoSIMU hosted scientific runtime and gated research intake."""
import asyncio
from contextlib import asynccontextmanager
import os
import re
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from hosted_runtime import probe
import hosted_cases as cases
import hosted_workflow as workflow

@asynccontextmanager
async def lifespan(app):
    runtime=await asyncio.to_thread(probe)
    print("PulmoSIMU AUT-C05 runtime: "+("READY" if runtime["ready"] else "NOT_READY"),flush=True)
    if not runtime["ready"]:
        raise RuntimeError("Scientific runtime readiness failed")
    app.state.runtime=runtime
    stop=asyncio.Event()
    task=asyncio.create_task(workflow.loop(stop))
    try:
        yield
    finally:
        stop.set()
        await task

app=FastAPI(title="PulmoSIMU Computational Service",version="2.2",
    description="Research scientific runtime; dispatch disabled",
    lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)

@app.middleware("http")
async def hosted_guard(request: Request,call_next):
    path=request.url.path
    read_only=path in ("/","/v1/capabilities") and request.method=="GET"
    case_route=(path=="/v1/cases" and request.method in ("GET","POST")) or (
        request.method=="GET" and re.fullmatch(r"/v1/cases/[a-f0-9-]{36}",path))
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
    allow_methods=["GET","POST"],allow_headers=["Authorization","Content-Type","X-Pulmo-Research-Attestation","X-Pulmo-CT-Quantity"])

@app.get("/")
async def root(request: Request):
    return {"service":"PulmoSIMU Computational Service","version":"2.2",
        "status":"healthy","runtime_ready":request.app.state.runtime["ready"],"profile":"AUT-C03",
        "research_intake_configured":cases.config() is not None,
        "normalization_configured":workflow.enabled(),
        "processing_enabled":False,"jobs_active":0,"jobs_total":0}

@app.get("/v1/capabilities")
async def capabilities(request: Request):
    return {**request.app.state.runtime,"profile":"AUT-C03",
            "research_intake_configured":cases.config() is not None,
            "medical_ingestion_enabled":False,"job_dispatch_enabled":False,
            "research_intake_max_bytes":cases.MAX_BYTES}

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

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="0.0.0.0",port=int(os.getenv("PORT","8001")))
