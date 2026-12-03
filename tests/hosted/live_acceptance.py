"""Live, read-only deployment contract check. No credentials or patient data."""
import json
import hashlib
import urllib.error
import urllib.request
from pathlib import Path
import sys

FRONT="https://pulmosimu.vercel.app"
BACK="https://pulmosimu-production.up.railway.app"
WORKSTATION="/experimental/hosted-workstation.html"
LIMIT=2*1024*1024
ROOT=Path(__file__).resolve().parents[2]
# Release-critical frontend source files, not private clinical data.
INTEGRATION_FILES=("experimental/hosted-workstation.html","experimental/anatomy/hosted-workstation.js","experimental/anatomy/hosted-anatomy-viewer.js","experimental/xr/hosted-campus.js","experimental/xr/hosted-airway.js","experimental/xr/hosted-passage.js","experimental/xr/hosted-rod-view.js","experimental/xr/hosted-evidence.js","experimental/xr/scientific-registry.js","experimental/xr/scientific-report.js","experimental/xr/procedural-immersive.js","experimental/xr/spatial-geometry.js","experimental/xr/hand-intent.js","experimental/xr/hand-manipulation.js","experimental/xr/hand-precision.js","experimental/xr/hand-examination.js","experimental/xr/video-scope.js","experimental/xr/surface-contact.js","experimental/xr/procedure-tower.js","index.html","experimental/laboratory.html","experimental/xr/upper-airway-review.js","experimental/xr/upper-airway-review-ui.js","experimental/xr/hosted-point-cloud.js","experimental/xr/physical-instrument-bench.js","experimental/validation-lab.html","experimental/xr/bronchoscopy-station.js","experimental/xr/spatial-experience.js","experimental/xr/spatial-ui.js","experimental/xr/reference-motion.js","experimental/anatomy-inspector.html","experimental/anatomy/workstation-shell.js","quest-short/index.html","experimental/anatomy/hosted-physiology-import.js","experimental/anatomy/hosted-physiology-analysis.js","experimental/anatomy/hosted-physiology-ui.js","experimental/anatomy/hosted-physiology-comparison.js","experimental/xr/measured-physiology-replay.js","experimental/xr/computed-physiology-review.js","experimental/physiology-workstation.html","experimental/anatomy/hosted-physiology-timeline.js","assets/physiology-workstation.css","assets/hosted-workstation.css")

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def request(url, method="GET", headers=None):
    r=urllib.request.Request(url,method=method,headers=headers or {})
    try:
        with urllib.request.build_opener(NoRedirect()).open(r,timeout=20) as res:
            body=res.read(LIMIT+1)
            if len(body)>LIMIT: raise AssertionError("Response exceeds limit")
            return res.status, res.headers, body
    except urllib.error.HTTPError as e:
        body=e.read(LIMIT+1)
        if len(body)>LIMIT: raise AssertionError("Error exceeds limit")
        return e.code,e.headers,body

def require(ok, message):
    if not ok: raise AssertionError(message)
    print("PASS:",message,flush=True)

def main():
    code,_,body=request(FRONT+WORKSTATION)
    require(code==200 and BACK.encode() in body and b"RESEARCH WORKSTATION" in body,
            "Canonical workstation serves expected endpoint policy")
    code,_,body=request(FRONT+"/experimental/anatomy/hosted-config.js")
    require(code==200 and ('backendOrigin:"'+BACK+'"').encode() in body,
            "Canonical client config serves exact Railway origin")
    code,h,body=request(BACK+"/v1/capabilities",headers={"Origin":FRONT})
    require(code==200,"Railway public HTTPS capabilities")
    require(h.get("Access-Control-Allow-Origin")==FRONT,"Canonical origin CORS response")
    require("no-store" in h.get("Cache-Control",""),"Capability response is not cached")
    data=json.loads(body)
    require(data.get("ready") is True,"Scientific runtime ready")
    require(data.get("storage",{}).get("ready") is True,"Mounted storage ready")
    require(data.get("model",{}).get("ready") is True and data["model"].get("state")=="WEIGHTS_VERIFIED","Model weights verified")
    digest=data["model"].get("manifest_sha256","")
    require(len(digest)==64 and all(c in "0123456789abcdef" for c in digest),"Model manifest digest present")
    require(data.get("benchmark",{}).get("status")=="PASSED","Analytical benchmark passed")
    require(data.get("clinical_navigation_allowed") is False,"Clinical navigation disabled")
    code,h,_=request(BACK+"/v1/cases",method="OPTIONS",headers={
        "Origin":FRONT,"Access-Control-Request-Method":"POST",
        "Access-Control-Request-Headers":"authorization,content-type,x-pulmo-research-attestation,x-pulmo-ct-quantity"})
    require(code in (200,204) and h.get("Access-Control-Allow-Origin")==FRONT,"Canonical upload preflight succeeds")
    code,h,_=request(BACK+"/v1/cases",method="OPTIONS",headers={
        "Origin":"https://invalid.example","Access-Control-Request-Method":"POST",
        "Access-Control-Request-Headers":"authorization"})
    require(h.get("Access-Control-Allow-Origin") is None,"Untrusted origin not granted CORS")
    code,_,body=request(BACK+"/v1/cases",headers={"Origin":FRONT})
    expected=401 if data.get("research_intake_configured") is True else 503
    require(code==expected,"Unauthenticated case access is rejected")
    if "--source-match" in sys.argv:
        failures=[]
        for rel in INTEGRATION_FILES:
            status,_,served=request(FRONT+"/"+rel)
            expected=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
            actual=hashlib.sha256(served).hexdigest()
            if status==200 and actual==expected:
                print("PASS: deployed source identity",rel,actual,flush=True)
            else:
                failures.append(rel)
                print("MISMATCH:",rel,"HTTP",status,"expected",expected,"served",actual,flush=True)
        require(not failures,"All integration-critical frontend files match the checked-out revision")
    print("LIVE_DEPLOYMENT_ACCEPTANCE=PASSED",flush=True)
    print("MODEL_MANIFEST_SHA256="+digest,flush=True)
    print("RESEARCH_INTAKE_CONFIGURED="+str(data.get("research_intake_configured") is True).lower(),flush=True)

if __name__=="__main__":
    main()
