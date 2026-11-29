"""Bounded deterministic numerical studies, not probabilistic uncertainty estimates."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import numpy as np
from browser_case_intake import require,read_json
from computational_assets import checked_file,file_hash
from case_fsi_experiment import run as fsi,verify
from stokes_convergence import run as mesh_study

def metrics(m):
    q=m["summary"]
    return {"peak_displacement_mm":q["peak_displacement_mm"],"peak_von_mises_Pa":q["peak_von_mises_Pa"],
            **{"outward_flux:"+k:v for k,v in q["patch_fluxes_m3_s"].items()}}

def sensitivity(prepared,output,config):
    root,receipt,interface,tracked=verify(prepared)
    out=Path(output).resolve();require(not out.exists() and out!=root and root not in out.parents,"Separate new output required")
    require(isinstance(config,dict) and set(config)=={"baseline","perturbations","operator_range_attested"} and config["operator_range_attested"] is True,"Explicit sensitivity study required")
    p=config["perturbations"];allowed={"young_modulus_Pa","viscosity_Pa_s","density_kg_m3","poisson_ratio"}
    require(isinstance(p,dict) and 1<=len(p)<=4 and set(p)<=allowed,"Unsupported perturbation parameters")
    base=config["baseline"];ex=base["experiment"]
    for k,v in p.items():
        require(type(ex.get(k)) in (int,float) and isinstance(v,list) and len(v)==2 and all(type(x) in (int,float) for x in v) and np.isfinite([*v,ex[k]]).all() and v[0]<ex[k]<v[1],"Explicit lower and upper values must bracket scalar baseline")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fsi-sensitivity-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        b=fsi(root,stage/"baseline",base);bm=metrics(b);rows=[]
        for k,v in sorted(p.items()):
            runs=[]
            for tag,value in zip(("lower","upper"),v):
                cfg=copy.deepcopy(base);cfg["experiment"][k]=value
                folder=stage/(k+"-"+tag);r=fsi(root,folder,cfg);m=metrics(r)
                require(set(m)==set(bm),"Observable mismatch")
                runs.append({"value":value,"observables":m,"result_sha256":file_hash(folder/"case-fsi.json"),"relative_changes":{n:(m[n]-y)/abs(y) if abs(y)>1e-20 else None for n,y in bm.items()}})
            slope={n:(runs[1]["observables"][n]-runs[0]["observables"][n])/(v[1]-v[0]) for n in bm}
            rows.append({"parameter":k,"baseline_value":ex[k],"runs":runs,"secant_sensitivity":slope,
                         "observed_range":{n:[min(bm[n],*(r["observables"][n] for r in runs)),max(bm[n],*(r["observables"][n] for r in runs))] for n in bm}})
        require(all(file_hash(p)==h for p,h in tracked.items()),"Study input changed")
        m={"schema":"pulmo.case-fsi-sensitivity/1","source_sha256":receipt["source_sha256"],"registry_sha256":receipt["registry_sha256"],
           "preparation_sha256":base["preparation_sha256"],"baseline_manifest_sha256":file_hash(stage/"baseline/case-fsi.json"),
           "configuration":config,"baseline_observables":bm,"parameters":rows,"runs_completed":1+2*len(p),
           "uncertainty_certified":False,"review":"PENDING","clinical_navigation_allowed":False,
           "limitations":["One-at-a-time deterministic perturbations; no joint interactions, probability distribution or confidence intervals","Ranges apply only to the supplied values and fixed geometry; no anatomical segmentation uncertainty"]}
        (stage/"sensitivity.json").write_text(json.dumps(m,indent=2,allow_nan=False))
        require(not out.exists(),"Output appeared");stage.rename(out)
    return m

def convergence(prepared,geometry,output,config):
    root=Path(prepared).resolve(strict=True);geo=Path(geometry).resolve(strict=True);out=Path(output).resolve()
    require(not out.exists() and out not in (root,geo) and root not in out.parents and geo not in out.parents,"Separate new output required")
    require(isinstance(config,dict) and set(config)=={"geometry_manifest_sha256","experiment","relative_tolerance","absolute_tolerance_m3_s"},"Explicit refinement comparison required")
    rel=config["relative_tolerance"];absolute=config["absolute_tolerance_m3_s"]
    require(type(rel) in (int,float) and type(absolute) in (int,float) and np.isfinite([rel,absolute]).all() and 0<rel<=.5 and 0<=absolute<=1e-3,"Invalid comparison tolerances")
    rp=checked_file(root,"domain-preparation.json");pp=checked_file(root,"execution-plan.json")
    r=read_json(rp);plan=read_json(pp)
    require(r.get("schema")=="pulmo.case-domain-preparation/1" and r.get("selection")=="airway_lumen" and r.get("resolution",{}).get("method")=="native exact crop" and r.get("mesh_request")=="volume","Prepared native airway mesh family required")
    index=checked_file(geo,"domain.json");meta=read_json(index);tracked={rp:file_hash(rp),pp:file_hash(pp),index:file_hash(index)}
    for name,expected in (("source.nii",r["source_sha256"]),("integrated-case.json",r["registry_sha256"]),("domain-ct.nii",plan["sources"]["ct"]["sha256"]),("domain-mask.nii",plan["sources"]["mask"]["sha256"])):
        p=checked_file(root/"source",name);h=file_hash(p);require(h==expected,"Prepared source identity mismatch");tracked[p]=h
    require(tracked[index]==config["geometry_manifest_sha256"] and meta["ct_sha256"]==plan["sources"]["ct"]["sha256"] and meta["mask_sha256"]==plan["sources"]["mask"]["sha256"] and meta["structure"]=="airway_lumen","Geometry identity mismatch")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".case-convergence-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";m=mesh_study(geo,stage,config["experiment"])
        require(all(file_hash(p)==h for p,h in tracked.items()),"Study input changed")
        rows=m["levels"];last=rows[-2:];checks={}
        for k,v in last[0]["patch_fluxes_m3_s"].items():
            w=last[1]["patch_fluxes_m3_s"][k]
            checks[k]={"absolute_change_m3_s":abs(w-v),"within_requested_tolerance":abs(w-v)<=absolute+rel*abs(w)}
        result={"schema":"pulmo.case-stokes-convergence/1","source_sha256":r["source_sha256"],"registry_sha256":r["registry_sha256"],
                "geometry_manifest_sha256":tracked[index],"convergence_report_sha256":file_hash(stage/"convergence.json"),
                "relative_tolerance":rel,"absolute_tolerance_m3_s":absolute,"finest_pair_flux_checks":checks,
                "all_flux_checks_within_tolerance":all(x["within_requested_tolerance"] for x in checks.values()),
                "convergence_certified":False,"review":"PENDING","clinical_navigation_allowed":False,
                "limitations":["Successive flux comparison only; no asymptotic order or error bound established","Fixed voxel-cell anatomy; mesh refinement does not reduce segmentation error"]}
        (stage/"case-convergence.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        require(not out.exists(),"Output appeared");stage.rename(out)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    s=sub.add_parser("sensitivity");s.add_argument("prepared");s.add_argument("output");s.add_argument("config_json")
    c=sub.add_parser("convergence");c.add_argument("prepared");c.add_argument("geometry");c.add_argument("output");c.add_argument("config_json")
    a=p.parse_args();cfg=read_json(Path(a.config_json))
    print(json.dumps(sensitivity(a.prepared,a.output,cfg) if a.mode=="sensitivity" else convergence(a.prepared,a.geometry,a.output,cfg),indent=2))
