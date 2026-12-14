"""R4.10–R4.14: explicit five-lobe steady equivalent-circuit research experiment.
Anatomical occupancy is evidence context, never a calibration of effective parameters.
"""
import hashlib
import json
import math
from pathlib import Path

LOBES=("LUL","LLL","RUL","RML","RLL")
FIELDS=("airway_length_mm","airway_radius_mm","fresh_fraction","arterial_resistance_Pa_s_m3","microvascular_resistance_Pa_s_m3","venous_resistance_Pa_s_m3")
FACTORS=("airway_radius_factor","arterial_resistance_factor","microvascular_resistance_factor","venous_resistance_factor","fresh_fraction_factor")
SCHEMA="pulmo.regional-twin-experiment/1"

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def exact(obj,keys):
    if not isinstance(obj,dict) or set(obj)!=set(keys):raise ValueError("Unexpected parameter structure")

def number(value,lo,hi):
    if type(value) not in (int,float) or not math.isfinite(value) or not lo<=value<=hi:raise ValueError("Parameter out of bounds")
    return float(value)

def validate(p):
    exact(p,("operator_parameters_attested","parameter_source","air_viscosity_Pa_s","airway_inlet_pressure_Pa","alveolar_pressure_Pa","arterial_pressure_Pa","venous_pressure_Pa","lobes","perturbations"))
    if p["operator_parameters_attested"] is not True or p["parameter_source"] not in ("ASSUMED_RESEARCH","OPERATOR_REPORTED"):raise ValueError("Explicit provenance required")
    number(p["air_viscosity_Pa_s"],1e-6,1e-3)
    for k in ("airway_inlet_pressure_Pa","alveolar_pressure_Pa","arterial_pressure_Pa","venous_pressure_Pa"):number(p[k],-1e5,1e5)
    if p["airway_inlet_pressure_Pa"]<=p["alveolar_pressure_Pa"] or p["arterial_pressure_Pa"]<=p["venous_pressure_Pa"]:raise ValueError("Positive driving gradients required")
    exact(p["lobes"],LOBES)
    for row in p["lobes"].values():
        exact(row,FIELDS);number(row["airway_length_mm"],.1,10000);number(row["airway_radius_mm"],.01,100);number(row["fresh_fraction"],0,1)
        for k in FIELDS[3:]:number(row[k],1e3,1e14)
    scenarios=p["perturbations"]
    if not isinstance(scenarios,list) or len(scenarios)>12:raise ValueError("Scenario budget")
    names=set()
    for s in scenarios:
        exact(s,("name","lobe","factors"))
        if not isinstance(s["name"],str) or not 1<=len(s["name"])<=60 or s["name"] in names or s["name"]=="baseline" or s["lobe"] not in LOBES:raise ValueError("Scenario identity")
        names.add(s["name"])
        if not isinstance(s["factors"],dict) or not s["factors"] or set(s["factors"])-set(FACTORS):raise ValueError("Unknown perturbation")
        for k,v in s["factors"].items():number(v,.01,1 if k=="fresh_fraction_factor" else 100)

def solve(p,scenario=None):
    rows={}
    for lobe,r in p["lobes"].items():
        f=scenario["factors"] if scenario and scenario["lobe"]==lobe else {}
        radius=r["airway_radius_mm"]*f.get("airway_radius_factor",1)*1e-3
        length=r["airway_length_mm"]*1e-3
        resistance=8*p["air_viscosity_Pa_s"]*length/(math.pi*radius**4)
        dp=p["airway_inlet_pressure_Pa"]-p["alveolar_pressure_Pa"]
        air=dp/resistance
        fresh=air*r["fresh_fraction"]*f.get("fresh_fraction_factor",1)
        ra,rc,rv=[r[k]*f.get(factor,1) for k,factor in zip(FIELDS[3:],FACTORS[1:4])]
        blood=(p["arterial_pressure_Pa"]-p["venous_pressure_Pa"])/(ra+rc+rv)
        pre=p["arterial_pressure_Pa"]-blood*ra
        post=p["venous_pressure_Pa"]+blood*rv
        residual=abs((pre-post)-blood*rc)
        if residual>1e-7*max(1,abs(p["arterial_pressure_Pa"]-p["venous_pressure_Pa"])):raise ValueError("Pressure balance failure")
        rows[lobe]={"airway_resistance_Pa_s_m3":resistance,"airway_flow_L_min":air*60000,"fresh_ventilation_L_min":fresh*60000,
          "airway_pressure_drop_Pa":dp,"airway_midpoint_pressure_Pa":p["airway_inlet_pressure_Pa"]-dp/2,
          "vascular_resistance_Pa_s_m3":ra+rc+rv,"blood_flow_L_min":blood*60000,"pre_microvascular_pressure_Pa":pre,"post_microvascular_pressure_Pa":post,
          "pressure_balance_residual_Pa":residual,"V_Q":fresh/blood}
    totals={k:math.fsum(r[k] for r in rows.values()) for k in ("airway_flow_L_min","fresh_ventilation_L_min","blood_flow_L_min")}
    totals["V_Q"]=totals["fresh_ventilation_L_min"]/totals["blood_flow_L_min"]
    for row in rows.values():
        row["ventilation_fraction"]=row["fresh_ventilation_L_min"]/totals["fresh_ventilation_L_min"] if totals["fresh_ventilation_L_min"] else None
        row["perfusion_fraction"]=row["blood_flow_L_min"]/totals["blood_flow_L_min"]
    return {"lobes":rows,"totals":totals}

def run(parent,out,p):
    validate(p)
    source=parent/"vascular.json";identity=sha(source)
    atlas=json.loads(source.read_text())
    regional=atlas.get("regional_correspondence",{})
    if atlas.get("schema")!="pulmo.atlas-vascular/1" or regional.get("state")!="REVIEW_PENDING":raise ValueError("Complete regional atlas required")
    context={}
    for lobe in LOBES:
        row=regional["lobes"][lobe]
        if row["lobe_voxels"]<=0 or any(row["structures"][k].get("mask_voxels",0)<=0 for k in ("airway","artery","vein")):raise ValueError("Incomplete lobar evidence")
        context[lobe]={"lobe_voxels":row["lobe_voxels"],"unassigned_voxels":row["unassigned_voxels"],"mask_volumes_ml":{k:row["structures"][k]["mask_volume_ml"] for k in ("airway","artery","vein")}}
    baseline=solve(p);scenarios=[]
    for s in p["perturbations"]:
        result=solve(p,s)
        result["delta_totals"]={k:result["totals"][k]-baseline["totals"][k] for k in baseline["totals"]}
        result["delta_lobes"]={l:{k:result["lobes"][l][k]-baseline["lobes"][l][k] for k in ("fresh_ventilation_L_min","blood_flow_L_min","V_Q")} for l in LOBES}
        scenarios.append({"scenario":s,**result})
    from r6_structure_function import compare, SCHEMA as HYDRAULIC_SCHEMA
    hydraulic_path=parent/"hydraulic-quality.json"
    hydraulic=None; hydraulic_hash=None
    if hydraulic_path.exists():
        hydraulic_hash=sha(hydraulic_path);hydraulic=json.loads(hydraulic_path.read_text())
        if hydraulic.get("schema")!=HYDRAULIC_SCHEMA or hydraulic.get("ct_sha256")!=atlas["ct_sha256"] or hydraulic.get("graph_sha256")!=sha(parent/"network-graph.json") or hydraulic.get("review")!="PENDING" or hydraulic.get("clinical_validation") is not False or hydraulic.get("clinical_navigation_allowed") is not False:raise ValueError("Hydraulic evidence lineage mismatch")
        if sha(hydraulic_path)!=hydraulic_hash:raise ValueError("Hydraulic evidence changed")
    comparison=compare(context,baseline,scenarios,hydraulic)
    comparison["hydraulic_sha256"]=hydraulic_hash
    comparison["model_inputs"]={k:p[k] for k in ("air_viscosity_Pa_s","airway_inlet_pressure_Pa","alveolar_pressure_Pa","arterial_pressure_Pa","venous_pressure_Pa","lobes")}
    comparison["parameter_source"]=p["parameter_source"]
    if sha(source)!=identity:raise ValueError("Atlas changed")
    out.mkdir()
    def write(name,obj):
        path=out/name;path.write_text(json.dumps(obj,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n");return {"sha256":sha(path),"bytes":path.stat().st_size}
    assets={"experiment.json":write("experiment.json",p)}
    report={"schema":SCHEMA,"atlas_vascular_sha256":identity,"ct_sha256":atlas["ct_sha256"],"review":"PENDING","clinical_navigation_allowed":False,
        "parameter_source":p["parameter_source"],"model":"Five independent parallel lobar equivalent circuits with fixed boundary pressures",
        "stages":{"R4.10":"Steady equivalent airway Poiseuille resistance","R4.11":"Series arterial, microvascular, venous resistance","R4.12":"Shared-lobe ventilation/perfusion ratio","R4.13":"Independent parameter perturbations","R4.14":"Identity-bound integrated scenario report"},
        "anatomical_context":context,"structure_function":comparison,"baseline":baseline,"scenarios":scenarios,"assets":assets,
        "limitations":["Effective parameters are explicit research assumptions, not CT-derived calibration","Steady fresh-ventilation proxy; no respiratory cycle or gas exchange","No vascular connection inferred from mask proximity","No autoregulation, compliance, shunt, collateral flow or clinical prediction","Fixed source pressures; no cardiac output or respiratory drive feedback"]}
    write("regional-twin-experiment.json",report)
    return report
