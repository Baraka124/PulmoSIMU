"""F40–42: source-linked respiratory/perfusion circuit and cycle-mean gas balances.
Open-loop research model; neither clinical prediction nor a cardiovascular pump.
"""
import json
import math
import re
from pathlib import Path
from regional_twin import LOBES, exact, number, sha

SCHEMA = "pulmo.cardiopulmonary-experiment/1"
SOURCE = "coupled-respiration-experiment.json"
OUTPUT = "cardiopulmonary-experiment.json"

def validate(p):
    exact(p, ("operator_parameters_attested","parameter_source","pulmonary_arterial_pressure_Pa",
              "pulmonary_venous_pressure_Pa","dry_gas_pressure_mmHg","fresh_gas_STPD_per_source_L",
              "inspired_O2_fraction","hemoglobin_g_dL","venous_PO2_mmHg","venous_PCO2_mmHg",
              "venous_CO2_content_ml_dL","CO2_slope_ml_dL_mmHg","P50_mmHg","hill_exponent","lobes"))
    if p["operator_parameters_attested"] is not True or p["parameter_source"] != "ASSUMED_RESEARCH":
        raise ValueError("Explicit assumed research parameters required")
    bounds = {"pulmonary_arterial_pressure_Pa":(-1000,20000),"pulmonary_venous_pressure_Pa":(-2000,15000),
              "dry_gas_pressure_mmHg":(100,1000),"fresh_gas_STPD_per_source_L":(.1,2),
              "inspired_O2_fraction":(.1,1),"hemoglobin_g_dL":(1,30),"venous_PO2_mmHg":(1,100),
              "venous_PCO2_mmHg":(1,150),"venous_CO2_content_ml_dL":(1,100),
              "CO2_slope_ml_dL_mmHg":(.001,2),"P50_mmHg":(10,60),"hill_exponent":(1,5)}
    for k,(lo,hi) in bounds.items():number(p[k],lo,hi)
    if p["pulmonary_arterial_pressure_Pa"] <= p["pulmonary_venous_pressure_Pa"]:
        raise ValueError("Positive pulmonary pressure head required")
    if p["venous_PO2_mmHg"] >= p["inspired_O2_fraction"]*p["dry_gas_pressure_mmHg"]:
        raise ValueError("Oxygen uptake domain requires inspired PO2 above venous PO2")
    if p["venous_PCO2_mmHg"] >= p["dry_gas_pressure_mmHg"] or p["CO2_slope_ml_dL_mmHg"]*p["venous_PCO2_mmHg"] > p["venous_CO2_content_ml_dL"]:
        raise ValueError("Invalid linear CO2 content domain")
    exact(p["lobes"], LOBES)
    for r in p["lobes"].values():
        exact(r,("reference_vascular_resistance_Pa_s_m3","volume_resistance_coefficient","fresh_fraction"))
        number(r["reference_vascular_resistance_Pa_s_m3"],1e5,1e12)
        number(r["volume_resistance_coefficient"],0,10)
        number(r["fresh_fraction"],0,1)

def saturation(po2,p):
    return 1/(1+(p["P50_mmHg"]/po2)**p["hill_exponent"]) if po2>0 else 0.

def oxygen_content(po2,p):
    return 1.34*p["hemoglobin_g_dL"]*saturation(po2,p)+.003*po2

def bisect(func,lo,hi):
    if func(lo)<-1e-10 or func(hi)>1e-10:raise ValueError("Unbracketed gas balance")
    for _ in range(90):
        mid=(lo+hi)/2
        if func(mid)>0:lo=mid
        else:hi=mid
    return (lo+hi)/2

def gas_exchange(v,q,p):
    """Cycle-mean fresh dry gas STPD L/min, blood L/min; contents mL/dL."""
    pv=p["venous_PO2_mmHg"];pcv=p["venous_PCO2_mmHg"];dry=p["dry_gas_pressure_mmHg"]
    pi=p["inspired_O2_fraction"]*dry;cv=oxygen_content(pv,p)
    ccv=p["venous_CO2_content_ml_dL"];slope=p["CO2_slope_ml_dL_mmHg"]
    if v==0 and q==0:
        return {"alveolar_PO2_mmHg":None,"alveolar_PCO2_mmHg":None,"end_capillary_O2_ml_dL":None,
                "end_capillary_CO2_ml_dL":None,"O2_uptake_ml_min":0.,"CO2_release_ml_min":0.,
                "O2_balance_residual_ml_min":0.,"CO2_balance_residual_ml_min":0.}
    # Independent dilute-gas balance: fixed dry gas flow, no nitrogen/volume correction.
    k=v*1000/dry;blood=q*10
    po=bisect(lambda x:k*(pi-x)-blood*(oxygen_content(x,p)-cv),pv,pi)
    pc=min(pcv,blood*slope*pcv/(k+blood*slope))
    co=oxygen_content(po,p);cc=ccv+slope*(pc-pcv)
    if po+pc>dry+1e-7:raise ValueError("Gas partial pressures exceed available dry pressure")
    uptake=blood*(co-cv);release=blood*(ccv-cc)
    ro=k*(pi-po)-uptake;rc=k*pc-release
    if max(abs(ro),abs(rc))>1e-7*max(1.,abs(uptake),abs(release)):raise ValueError("Gas exchange conservation failure")
    return {"alveolar_PO2_mmHg":po,"alveolar_PCO2_mmHg":pc,"end_capillary_O2_ml_dL":co,
            "end_capillary_CO2_ml_dL":cc,"O2_uptake_ml_min":uptake,"CO2_release_ml_min":release,
            "O2_balance_residual_ml_min":ro,"CO2_balance_residual_ml_min":rc}

def solve(source,p):
    validate(p)
    if source.get("schema")!="pulmo.coupled-respiration-experiment/1" or source.get("review")!="PENDING" or source.get("clinical_navigation_allowed") is not False or source.get("lobes")!=list(LOBES):
        raise ValueError("Verified coupled respiration required")
    if not isinstance(source.get("ct_sha256"),str) or not re.fullmatch(r"[0-9a-f]{64}",source["ct_sha256"]):raise ValueError("Invalid source CT identity")
    frames=source["last_cycle"]["frames"]
    if not isinstance(frames,list) or not 41<=len(frames)<=201:raise ValueError("Invalid cycle budget")
    times=[number(f["time_s"],0,120) for f in frames]
    duration=times[-1]-times[0]
    if times[0]!=0 or duration<=0 or any(y<=x for x,y in zip(times,times[1:])):
        raise ValueError("Invalid source time grid")
    pa=p["pulmonary_arterial_pressure_Pa"];pv=p["pulmonary_venous_pressure_Pa"]
    result=[];volume=[0.]*5;blood_volume=[0.]*5
    for i,f in enumerate(frames):
        fields=(f["flow_L_s"],f["alveolar_pressure_Pa"],f["deformation"]["achieved_voxel_center_volume_fraction"])
        if any(not isinstance(a,list) or len(a)!=5 for a in fields):raise ValueError("Invalid regional respiratory state")
        dt=times[i]-times[i-1] if i else 0.
        perf=[];res=[];down=[];residual=[]
        for j,l in enumerate(LOBES):
            flow=number(fields[0][j],-1000,1000);alv=number(fields[1][j],-100000,100000)
            J=1+number(fields[2][j],-.999,10)
            r=p["lobes"][l]
            resistance=r["reference_vascular_resistance_Pa_s_m3"]*(1+r["volume_resistance_coefficient"]*math.log(J)**2)
            downstream=max(alv,pv);head=max(pa-downstream,0.)
            q=head/resistance;err=abs(q*resistance-head)
            if err>1e-8*max(1.,head):raise ValueError("Perfusion pressure balance failure")
            perf.append(q*60000);res.append(resistance);down.append(downstream);residual.append(err)
            volume[j]+=max(flow,0)*dt
            blood_volume[j]+=q*1000*dt
        result.append({"time_s":times[i],"regional_perfusion_L_min":perf,"vascular_resistance_Pa_s_m3":res,
                       "effective_downstream_pressure_Pa":down,"pressure_balance_residual_Pa":residual,
                       "pulmonary_flow_L_min":math.fsum(perf)})
    rows={}
    for i,l in enumerate(LOBES):
        ventilation=volume[i]*60/duration
        q=blood_volume[i]*60/duration
        fresh=ventilation*p["lobes"][l]["fresh_fraction"]
        std=fresh*p["fresh_gas_STPD_per_source_L"]
        rows[l]={"inspired_ventilation_L_min":ventilation,"fresh_ventilation_source_L_min":fresh,
                 "fresh_ventilation_STPD_L_min":std,"mean_perfusion_L_min":q,"V_Q_source":fresh/q if q else None,
                 **gas_exchange(std,q,p)}
    total_q=math.fsum(r["mean_perfusion_L_min"] for r in rows.values())
    if total_q<=0:raise ValueError("No pulmonary perfusion across source cycle")
    # Perfusion-weighted *content*, not mean saturation or partial pressure.
    def mix(key):return math.fsum(r["mean_perfusion_L_min"]*r[key] for r in rows.values() if r["mean_perfusion_L_min"]>0)/total_q
    ca=mix("end_capillary_O2_ml_dL");cc=mix("end_capillary_CO2_ml_dL")
    uptake=math.fsum(r["O2_uptake_ml_min"] for r in rows.values())
    release=math.fsum(r["CO2_release_ml_min"] for r in rows.values())
    cv=oxygen_content(p["venous_PO2_mmHg"],p)
    rc=release-10*total_q*(p["venous_CO2_content_ml_dL"]-cc)
    ro=uptake-10*total_q*(ca-cv)
    if max(abs(ro),abs(rc))>1e-7*max(1.,abs(uptake),abs(release)):raise ValueError("Blood mixing balance failure")
    arterial_po2=bisect(lambda x:ca-oxygen_content(x,p),p["venous_PO2_mmHg"],p["inspired_O2_fraction"]*p["dry_gas_pressure_mmHg"])
    total_fresh=math.fsum(r["fresh_ventilation_source_L_min"] for r in rows.values())
    return {"frames":result,"lobes":rows,"totals":{"mean_pulmonary_flow_L_min":total_q,
              "fresh_ventilation_source_L_min":total_fresh,"V_Q_source":total_fresh/total_q,
              "mixed_arterial_O2_ml_dL":ca,"mixed_arterial_CO2_ml_dL":cc,
              "equivalent_arterial_PO2_mmHg":arterial_po2,"equivalent_arterial_saturation_fraction":saturation(arterial_po2,p),
              "oxygen_delivery_proxy_ml_min":10*total_q*ca,"O2_uptake_ml_min":uptake,"CO2_release_ml_min":release,
              "O2_mixing_residual_ml_min":ro,"CO2_mixing_residual_ml_min":rc}}

def run(parent,out,p):
    parent=Path(parent);out=Path(out)
    path=parent/SOURCE;identity=sha(path);source=json.loads(path.read_text())
    solved=solve(source,p)
    if sha(path)!=identity:raise ValueError("Coupled source changed")
    out.mkdir()
    def write(name,obj):
        f=out/name;f.write_text(json.dumps(obj,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n")
        return {"bytes":f.stat().st_size,"sha256":sha(f)}
    report={"schema":SCHEMA,"parent_manifest_sha256":identity,"ct_sha256":source["ct_sha256"],
            "review":"PENDING","clinical_navigation_allowed":False,"parameters":p,"lobes":list(LOBES),
            "model":"Pressure-driven respiration-dependent pulmonary circuit with cycle-mean open-loop gas exchange",
            "results":solved,"assets":{"experiment.json":write("experiment.json",p)},
            "limitations":["Explicit assumed parameters; no CT-derived perfusion or patient calibration.",
            "Perfusion is quasi-steady parallel lobar resistance with an assumed U-shaped volume law and alveolar waterfall boundary; no pulsatile vascular compliance or cardiac pump.",
            "Gas exchange uses independent cycle-mean O2 and CO2 balances, complete end-capillary equilibration, fixed dry fresh-gas flow, Hill O2 curve and linear CO2 content. No diffusion limitation, Haldane/Bohr correction or inert gas conservation.",
            "No feedback to breathing, systemic circulation, metabolism or mixed venous gas; oxygen delivery uses pulmonary flow as a no-shunt systemic flow proxy, not measured cardiac output.",
            "One source cycle may not be periodic; V/Q uses source fresh-gas volume basis, gas balances use explicitly converted dry STPD volumes. Not clinical prediction."]}
    write(OUTPUT,report);return report
