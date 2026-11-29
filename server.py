"""PulmoSIMU hosted scientific runtime.
Only read-only health and capability routes exist. Legacy pipeline algorithms
remain in their own modules; the unauthenticated upload API is retired.
"""
import asyncio
from contextlib import asynccontextmanager
import os
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from hosted_runtime import probe

@asynccontextmanager
async def lifespan(app):
    runtime=await asyncio.to_thread(probe)
    print("PulmoSIMU AUT-C01 runtime: "+("READY" if runtime["ready"] else "NOT_READY"),flush=True)
    if not runtime["ready"]:
        raise RuntimeError("Scientific runtime readiness failed")
    app.state.runtime=runtime
    yield

app=FastAPI(title="PulmoSIMU Computational Service",version="2.0",
    description="Research scientific runtime; ingestion and dispatch disabled",
    lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)

allowed=os.getenv("ALLOWED_ORIGIN","https://pulmosimu.vercel.app")
app.add_middleware(CORSMiddleware,allow_origins=[allowed] if allowed.startswith("https://") or allowed.startswith("http://localhost:") else [],
    allow_methods=["GET"],allow_headers=[])

@app.middleware("http")
async def hosted_guard(request: Request,call_next):
    if request.url.path in ("/","/v1/capabilities") and request.method=="GET":
        if not getattr(request.app.state,"runtime",{}).get("ready"):
            return JSONResponse(status_code=503,content={"code":"RUNTIME_NOT_READY"})
        response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        return response
    return JSONResponse(status_code=503,content={"detail":"Processing disabled pending authenticated study ingestion","code":"PROCESSING_NOT_ENABLED"})

@app.get("/")
async def root(request: Request):
    return {"service":"PulmoSIMU Computational Service","version":"2.0",
        "status":"healthy","runtime_ready":request.app.state.runtime["ready"],"profile":"AUT-C01",
        "processing_enabled":False,"jobs_active":0,"jobs_total":0}

@app.get("/v1/capabilities")
async def capabilities(request: Request):
    return request.app.state.runtime

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="0.0.0.0",port=int(os.getenv("PORT","8001")))
