"""Hosted CPU runtime readiness; never accepts medical data or executes HTTP jobs."""
from importlib import import_module,metadata
from pathlib import Path
import sys
import math
from functools import lru_cache

ENGINE=Path(__file__).resolve().parent/"experimental"/"anatomy"
WORKFLOWS={
 "case_session":"case_execution_session",
 "image_intake":"imaging_intake",
 "branch_geometry":"branch_geometry_workflow",
 "numerical_domain":"numerical_domain_workflow",
 "steady_airflow":"anatomical_flow_workflow",
 "transient_airflow":"transient_flow_workflow",
 "steady_fluid":"stokes_workflow",
 "transient_fluid":"transient_fem_workflow",
 "haemodynamics":"pulmonary_haemodynamics_workflow",
 "linear_solid":"linear_solid_workflow",
 "hyperelastic_solid":"hyperelastic_solid_workflow",
 "fluid_structure":"fsi_workflow",
 "numerical_study":"case_numerical_study",
}
@lru_cache(maxsize=1)
def probe():
    result={"schema":"pulmo.hosted-runtime/1","profile":"AUT-C01","ready":False,
            "processing_enabled":False,"medical_ingestion_enabled":False,"job_dispatch_enabled":False,
            "clinical_navigation_allowed":False,"workflows":{},"benchmark":{"status":"NOT_RUN"}}
    try:
        if not ENGINE.is_dir():raise RuntimeError("Engine path missing")
        if str(ENGINE) not in sys.path:sys.path.insert(0,str(ENGINE))
        for name,module in WORKFLOWS.items():
            try:
                m=import_module(module)
                result["workflows"][name]="IMPORT_READY"
            except Exception:
                result["workflows"][name]="UNAVAILABLE"
        if not all(v=="IMPORT_READY" for v in result["workflows"].values()):return result
        from steady_network_physics import solve
        # Manufactured, fixed, two-resistance series system; no patient inputs.
        r=solve([{"id":0,"start":0,"end":1,"resistance_Pa_s_m3":1e6},
                 {"id":1,"start":1,"end":2,"resistance_Pa_s_m3":2e6}],{0:3.,2:0.},{})
        q=r["quality"];flows=[e["flow_m3_s"] for e in r["edges"]]
        pressure=next(n["pressure_Pa"] for n in r["nodes"] if n["id"]==1)
        ok=all(math.isclose(v,1e-6,rel_tol=1e-10) for v in flows) and math.isclose(pressure,2.,rel_tol=1e-10) and q["max_internal_mass_balance_m3_s"]<1e-12 and abs(q["power_balance_residual_W"])<1e-12
        result["benchmark"]={"status":"PASSED" if ok else "FAILED","name":"fixed analytical series resistance network"}
        result["dependency_versions"]={n:metadata.version(n) for n in ("numpy","scipy","scikit-image","nibabel","pydicom","SimpleITK")}
        result["ready"]=bool(ok)
    except Exception:
        result["benchmark"]={"status":"FAILED","name":"fixed analytical series resistance network"}
    return result

if __name__=="__main__":
    import json
    r=probe();print(json.dumps(r,indent=2))
    if not r["ready"]:raise SystemExit(1)
