"""PHY09: local measured-flow handoff to an existing reviewed steady airway network.

Inspect first; solve only with an operator-completed, content-bound review.
No hosted submissions, no automatic subject matching, no clinical validation.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
from computational_assets import checked_file, file_hash
from transient_flow_workflow import run as transient

HERE=Path(__file__).resolve().parent
HEX=re.compile(r"[a-f0-9]{64}")
PARAMETERS={"pressure_waveforms_Pa","compliances_m3_Pa","initial_pressures_Pa","quadratic_losses_Pa_s2_m6"}

def read(path,limit):
    if not path.is_file() or not 0<path.stat().st_size<=limit:raise ValueError("Missing or oversized input")
    raw=path.read_bytes()
    if len(raw)>limit:raise ValueError("Oversized input")
    return json.loads(raw)

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")

def inspect(csv,export,parent):
    csv=Path(csv).resolve(strict=True);export=Path(export).resolve(strict=True);parent=Path(parent).resolve(strict=True)
    if not csv.is_file() or not 0<csv.stat().st_size<=16000000:raise ValueError("Invalid source CSV")
    if not export.is_file() or not 0<export.stat().st_size<=2000000:raise ValueError("Invalid boundary export")
    verified=json.loads(subprocess.run(["node",str(HERE/"measured_boundary_verify.cjs"),str(csv),str(export)],check=True,capture_output=True,text=True,timeout=60).stdout)
    manifest=checked_file(parent,"flow-experiment.json");mh=file_hash(manifest);m=read(manifest,262144)
    if m.get("schema")!="pulmo.anatomical-flow-experiment/1" or m.get("structure")!="airway_lumen" or m.get("operator_selection_attested") is not True:
        raise ValueError("Operator-selected source-linked steady airway package required")
    if not all(isinstance(m.get(k),str) and HEX.fullmatch(m[k]) for k in ("ct_sha256","mask_sha256")):
        raise ValueError("Missing original source identities")
    network=checked_file(parent,"network.json");nh=file_hash(network);info=m["assets"]["network.json"]
    if info["sha256"]!=nh or info["bytes"]!=network.stat().st_size:raise ValueError("Network integrity mismatch")
    n=read(network,20000000);edges=n["edges"]
    if not isinstance(edges,list) or not 1<=len(edges)<=10000:raise ValueError("Invalid network size")
    ids=[];degree=Counter()
    for e in edges:
        k,i,j=e["id"],e["start"],e["end"];r=e["resistance_Pa_s_m3"]
        if any(type(x) is not int or not 0<=x<=99999999 for x in (k,i,j)) or i==j or type(r) not in (int,float) or not math.isfinite(r) or not 1e-3<=r<=1e20:
            raise ValueError("Invalid edge identity or resistance")
        ids.append(k);degree.update((i,j))
    if len(set(ids))!=len(ids) or sorted(ids)!=n["selected_branch_ids"] or len(ids)!=m["selected_branch_count"]:
        raise ValueError("Network selection mismatch")
    binding={"source_sha256":verified["sourceSha256"],"boundary_export_sha256":verified["exportSha256"],"parent_manifest_sha256":mh,"network_sha256":nh}
    if file_hash(csv)!=binding["source_sha256"] or file_hash(export)!=binding["boundary_export_sha256"] or file_hash(manifest)!=mh or file_hash(network)!=nh:
        raise ValueError("Input changed during inspection")
    report={"schema":"pulmo.measured-anatomical-review/1","binding":binding,"ct_sha256":m["ct_sha256"],"mask_sha256":m["mask_sha256"],
            "original_ct_mask_rehashed":False,"source_authenticity_verified":False,"subject_match_verified":False,
            "nodes":sorted(degree),"terminal_nodes":sorted(k for k,v in degree.items() if v==1),
            "edges":[{k:e[k] for k in ("id","start","end","resistance_Pa_s_m3")} for e in edges],
            "time_samples":len(verified["boundary"]["times_s"]),"source_window_s":verified["boundary"]["sourceTimeS"],
            "review_template":{"binding":binding,"injection_node":None,"flow_sign":None,"source_relationship":None,
             "parameter_basis":"","parameters":{k:{} for k in sorted(PARAMETERS)},"operator_parameters_attested":False},
            "limitations":["Review eligible terminal IDs against the reconstruction; no anatomical inlet inferred.",
                           "Original CT and mask were not independently rehashed; package lineage only.",
                           "Venturi pressure is not imposed; no inferred compliance or terminal conditions."]}
    return report,verified["boundary"]

def solve(csv,export,parent,review,output):
    csv=Path(csv).resolve(strict=True);export=Path(export).resolve(strict=True);parent=Path(parent).resolve(strict=True);review=Path(review).resolve(strict=True)
    out=Path(output).resolve()
    if out.exists() or out==parent or parent in out.parents or any(out==p or out in p.parents for p in (csv,export,review)):
        raise ValueError("Separate new output directory required")
    rh=file_hash(review);r=read(review,2000000)
    report,b=inspect(csv,export,parent)
    if not isinstance(r,dict) or set(r)!=set(report["review_template"]) or r["operator_parameters_attested"] is not True or r["binding"]!=report["binding"]:
        raise ValueError("Explicit operator attestation and exact current input binding required")
    node=r["injection_node"];sign=r["flow_sign"]
    if type(node) is not int or node not in report["terminal_nodes"] or type(sign) is not int or sign not in (-1,1):
        raise ValueError("Select an explicitly reviewed terminal node and flow sign")
    if r["source_relationship"] not in ("UNPAIRED_RESEARCH","OPERATOR_DECLARED_MATCH_UNVERIFIED") or not isinstance(r["parameter_basis"],str) or not 1<=len(r["parameter_basis"].strip())<=2000:
        raise ValueError("Declare source relationship and physical parameter basis")
    p=r["parameters"]
    if not isinstance(p,dict) or set(p)!=PARAMETERS or not all(isinstance(v,dict) for v in p.values()) or not p["pressure_waveforms_Pa"]:
        raise ValueError("Explicit pressure reference and parameter objects required")
    if str(node) in p["pressure_waveforms_Pa"]:raise ValueError("Injection cannot share prescribed pressure node")
    cfg={**p,"times_s":b["times_s"],"injection_waveforms_m3_s":{str(node):[sign*q for q in b["flow_m3_s"]]},"operator_parameters_attested":True}
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".measured-anatomical-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        result=transient(parent,stage/"result",cfg)
        binding=report["binding"]
        if result["parent_manifest_sha256"]!=binding["parent_manifest_sha256"] or result["network_sha256"]!=binding["network_sha256"]:
            raise ValueError("Solver parent identity mismatch")
        if file_hash(csv)!=binding["source_sha256"] or file_hash(export)!=binding["boundary_export_sha256"] or file_hash(review)!=rh:
            raise ValueError("Source or review changed during solve")
        for name,info in result["assets"].items():
            f=checked_file(stage/"result",name)
            if f.stat().st_size!=info["bytes"] or file_hash(f)!=info["sha256"]:raise ValueError("Solver result integrity mismatch")
        dump(stage/"input-review.json",r);dump(stage/"verified-boundary.json",b)
        provenance={"schema":"pulmo.measured-anatomical-experiment/1","classification":"OPERATOR_REVIEWED_RESEARCH_INPUT_NOT_VALIDATION",
                    "binding":binding,"review_sha256":rh,"ct_sha256":report["ct_sha256"],"mask_sha256":report["mask_sha256"],
                    "result_manifest_sha256":file_hash(stage/"result"/"transient-experiment.json"),
                    "source_relationship":r["source_relationship"],"injection_node":node,"flow_sign":sign,
                    "imposed_net_volume_m3":sign*b["solverNetVolumeM3"],"source_boundary_volume_residual_m3":b["volumeResidualM3"],
                    "quality":result["quality"],"original_ct_mask_rehashed":False,"source_authenticity_verified":False,
                    "subject_match_verified":False,"measured_pressure_used":False,"independent_validation":False,
                    "clinical_validated":False,"clinical_navigation_allowed":False,"review":"PENDING",
                    "limitations":["Imposed source flow is not independent validation.","Parent is a selected circular-equivalent network, not full CFD.",
                                   "No inferred calibration or patient association."],
                    "assets":{name:{"sha256":file_hash(stage/name),"bytes":(stage/name).stat().st_size} for name in ("input-review.json","verified-boundary.json")}}
        dump(stage/"measured-anatomical-experiment.json",provenance)
        if out.exists():raise ValueError("Output appeared during solve")
        stage.rename(out)
    return provenance

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest="command",required=True)
    for command in ("inspect","solve"):
        p=sub.add_parser(command);p.add_argument("--csv",required=True);p.add_argument("--boundary",required=True);p.add_argument("--parent",required=True)
        if command=="solve":p.add_argument("--review",required=True);p.add_argument("--output",required=True)
    a=cli.parse_args()
    if a.command=="inspect":print(json.dumps(inspect(a.csv,a.boundary,a.parent)[0],indent=2,allow_nan=False))
    else:print(json.dumps(solve(a.csv,a.boundary,a.parent,a.review,a.output),indent=2,allow_nan=False))
