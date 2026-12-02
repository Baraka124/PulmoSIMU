"""PHY10 — calibrate on one acquisition, evaluate a separately declared acquisition.

Local research only. Raw-file identity and operator declarations do not establish
independent measurement validity, calibration accuracy, or patient matching.
"""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from computational_assets import checked_file,file_hash
from anatomical_flow_workflow import boundary_map
from inverse_physiology_workflow import run as calibrate
from transient_network_physics import simulate

PHYSICAL={"times_s","pressure_waveforms_Pa","compliances_m3_Pa","initial_pressures_Pa","quadratic_losses_Pa_s2_m6","injection_waveforms_m3_s"}
def read(path,limit):
    if not 0<path.stat().st_size<=limit:raise ValueError("Invalid input size")
    return json.loads(path.read_bytes())
def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
def acquisition(path,raw):
    if not raw.is_file() or not 0<raw.stat().st_size<=16000000:raise ValueError("Bounded original recording required")
    x=read(path,4000000)
    if set(x)!={"acquisition_id","raw_sha256","measurement_basis","operator_acquisition_attested","config"} or x["operator_acquisition_attested"] is not True:
        raise ValueError("Explicit acquisition declaration required")
    if x["raw_sha256"]!=file_hash(raw) or any(not isinstance(x[k],str) or not 1<=len(x[k].strip())<=512 for k in ("acquisition_id","measurement_basis")):
        raise ValueError("Acquisition identity or measurement basis invalid")
    return x
def wave(mapping):return {k:mapping[str(k)] for k in boundary_map({k:0 for k in mapping})}
def guard_outputs(edges,cfg,obs):
    # Reject known directly prescribed channels, including forced single-edge
    # terminals with no storage. Other dependent observables remain possible.
    nodes={v for e in edges for v in (e["start"],e["end"])}
    deg={n:sum(n in (e["start"],e["end"]) for e in edges) for n in nodes}
    forced={int(k) for k in cfg["injection_waveforms_m3_s"] if k not in cfg["compliances_m3_Pa"] and deg.get(int(k))==1}
    forced_edges={e["id"] for e in edges if e["start"] in forced or e["end"] in forced}
    allowed={"pressure_Pa","flow_m3_s","compliant_volume_m3","external_injection_m3_s"}
    for o in obs:
        k,i=o["quantity"],o["id"]
        if k not in allowed or type(i) is not int or (k=="pressure_Pa" and str(i) in cfg["pressure_waveforms_Pa"]) or (k=="flow_m3_s" and i in forced_edges) or (k=="compliant_volume_m3" and str(i) not in cfg["compliances_m3_Pa"]) or (k=="external_injection_m3_s" and str(i) not in cfg["pressure_waveforms_Pa"]):
            raise ValueError("Prescribed or unsupported observed channel")
def run(parent,fit_spec,fit_raw,evaluation_spec,evaluation_raw,output):
    parent=Path(parent).resolve(strict=True)
    inputs=[Path(x).resolve(strict=True) for x in (fit_spec,fit_raw,evaluation_spec,evaluation_raw)]
    out=Path(output).resolve()
    if out.exists() or out==parent or parent in out.parents or any(out==p or out in p.parents for p in inputs):raise ValueError("Separate new output required")
    digests=[file_hash(p) for p in inputs]
    a,b=acquisition(*inputs[:2]),acquisition(*inputs[2:])
    if a["acquisition_id"]==b["acquisition_id"] or a["raw_sha256"]==b["raw_sha256"]:raise ValueError("Separate acquisition IDs and raw byte identities required")
    mpath=checked_file(parent,"flow-experiment.json");m=read(mpath,262144);npath=checked_file(parent,"network.json");mh,nh=file_hash(mpath),file_hash(npath)
    if m.get("schema")!="pulmo.anatomical-flow-experiment/1" or m.get("structure")!="airway_lumen" or m["assets"]["network.json"]["sha256"]!=nh or m["assets"]["network.json"]["bytes"]!=npath.stat().st_size:raise ValueError("Source network integrity mismatch")
    edges=read(npath,20000000)["edges"]
    f=a["config"];v=b["config"]
    if set(v)!=PHYSICAL|{"observations","operator_parameters_attested"} or v["operator_parameters_attested"] is not True:raise ValueError("Explicit evaluation parameters required")
    if not isinstance(v["observations"],list) or not 1<=len(v["observations"])<=32:raise ValueError("Explicit evaluation observations required")
    guard_outputs(edges,f,f["observations"]);guard_outputs(edges,v,v["observations"])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".independent-physiology-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        fitted=calibrate(parent,stage/"calibration",f)
        if fitted["parent_manifest_sha256"]!=mh or fitted["network_sha256"]!=nh:raise ValueError("Calibration parent changed")
        report=read(stage/"calibration"/"fit-report.json",4000000)
        calibrated_edges=[dict(e) for e in edges];byid={e["id"]:e for e in calibrated_edges}
        comp=boundary_map(v["compliances_m3_Pa"]);base=boundary_map(f["compliances_m3_Pa"])
        # Freeze absolute calibrated values. Evaluation cannot substitute a
        # different baseline for fitted compliance or run an optimizer.
        for est in report["estimates"]:
            for key,value in est["estimated_SI_values"].items():
                i=int(key)
                if est["kind"]=="resistance":byid[i]["resistance_Pa_s_m3"]=value
                else:
                    if i not in comp or comp[i]!=base[i]:raise ValueError("Evaluation must retain fitted compliance baseline")
                    comp[i]=value
        solved=simulate(calibrated_edges,v["times_s"],wave(v["pressure_waveforms_Pa"]),comp,boundary_map(v["initial_pressures_Pa"]),quadratic_losses=boundary_map(v["quadratic_losses_Pa_s2_m6"]),injection_waveforms=wave(v["injection_waveforms_m3_s"]))
        nodes={int(k):i for i,k in enumerate(solved["node_ids"])};branches={int(k):i for i,k in enumerate(solved["edge_ids"])}
        rows=[];seen=set();weighted=[]
        for o in v["observations"]:
            if set(o)!={"quantity","id","sample_indices","values","sigma"}:raise ValueError("Explicit evaluation channel and uncertainty required")
            k,i,idx=o["quantity"],o["id"],o["sample_indices"];mapping=branches if k=="flow_m3_s" else nodes
            if i not in mapping or not isinstance(idx,list) or not idx or any(type(j) is not int or not 0<=j<len(solved["times_s"]) for j in idx) or len(set(idx))!=len(idx):raise ValueError("Invalid evaluation sample identity")
            keys={(k,i,j) for j in idx}
            if seen&keys:raise ValueError("Duplicate evaluation sample")
            seen|=keys
            if len(seen)>2000:raise ValueError("Evaluation observation budget exceeded")
            obs=np.asarray(o["values"],dtype=float);sigma=np.asarray(o["sigma"],dtype=float)
            if sigma.ndim==0:sigma=np.full(len(idx),float(sigma))
            if obs.shape!=(len(idx),) or sigma.shape!=obs.shape or not np.isfinite(obs).all() or not np.isfinite(sigma).all() or np.any(sigma<=0):raise ValueError("Invalid observations or uncertainty")
            pred=solved[k][idx,mapping[i]];res=pred-obs;w=res/sigma
            if not np.isfinite(w).all():raise ValueError("Nonfinite residual")
            weighted.extend(w.tolist())
            rows.append({"quantity":k,"id":i,"sample_indices":idx,"observed":obs.tolist(),"predicted":pred.tolist(),"sigma":sigma.tolist(),"rmse_SI":float(np.sqrt(np.mean(res**2))),"bias_SI":float(np.mean(res))})
        quality=solved.pop("quality")
        np.savez_compressed(stage/"evaluation-fields.npz",**solved)
        dump(stage/"acquisition-fit.json",a);dump(stage/"acquisition-evaluation.json",b)
        result={"schema":"pulmo.separate-acquisition-evaluation/1","parent_manifest_sha256":mh,"network_sha256":nh,"input_sha256":digests,"calibration_manifest_sha256":file_hash(stage/"calibration"/"inverse-experiment.json"),
                "calibration_estimates":report["estimates"],"fit_weighted_RMSE":report["fit_weighted_RMSE"],"within_acquisition_holdout_weighted_RMSE":report["holdout_weighted_RMSE"],
                "evaluation_weighted_RMSE":float(np.sqrt(np.mean(np.asarray(weighted)**2))),"evaluation_samples":len(weighted),"evaluation_channels":rows,"forward_quality":quality,
                "identifiability_review_required":report["identifiability_review_required"],"evaluation_refitted":False,"distinct_raw_byte_identities":True,"acquisition_independence_operator_declared":True,
                "raw_measurement_calibration_verified":False,"independent_validation_verified":False,"clinical_validated":False,"clinical_navigation_allowed":False,"review":"PENDING",
                "assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir() if p.is_file()},
                "limitations":["Operator supplied aligned observations and uncertainty; raw hashes do not verify calibration or independence.","Known directly forced output channels rejected; other correlations and model discrepancy require review.","No clinical thresholds or automatic validation verdict."]}
        if [file_hash(p) for p in inputs]!=digests or file_hash(mpath)!=mh or file_hash(npath)!=nh:raise ValueError("Inputs changed during evaluation")
        dump(stage/"separate-acquisition-report.json",result)
        if out.exists():raise ValueError("Output appeared")
        stage.rename(out)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","fit_spec","fit_raw","evaluation_spec","evaluation_raw","output"):p.add_argument(name)
    a=p.parse_args();print(json.dumps(run(a.parent,a.fit_spec,a.fit_raw,a.evaluation_spec,a.evaluation_raw,a.output),indent=2,allow_nan=False))
