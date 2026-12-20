"""AR.13–14: two-grid temporal sensitivity and independent conservation audit.

The published solution is never replaced by the alternate run. This is
descriptive numerical evidence, not proof of convergence or clinical validity.
"""
import copy
import math
import numpy as np
from regional_twin import LOBES

PROFILE="AR13-14/1"
LIMITS={"volume_reference_fraction":.01,"flow_peak_fraction":.10,"mapped_volume_fraction":.01,"tracheal_pressure_scale_fraction":.05}
VECTOR_FIELDS=("volume_ml","flow_L_s","pleural_pressure_Pa","alveolar_pressure_Pa","effective_resistance_Pa_s_m3","mapped_fraction")
SCALAR_FIELDS=("time_s","total_flow_L_s","pressure_trachea_Pa","pressure_balance_residual_Pa")

def alternate_steps(p):
    b=p["mechanics"];n=b["steps_per_cycle"]
    # Prefer doubled resolution; near the existing ceiling replay at a
    # coarser resolution instead. Never exceed the original worker budget.
    return n*2 if n*2<=200 and n*2*b["cycles"]<=1000 else max(40,n//2)

def compact_frame(f):
    return {**{k:f[k] for k in SCALAR_FIELDS},**{k:f[k] for k in VECTOR_FIELDS if k!="mapped_fraction"},
        "mapped_fraction":f["deformation"]["achieved_voxel_center_volume_fraction"]}

def primary_frames(report):
    p=report["parameters"];b=p["mechanics"]
    refs=np.array([b["lobes"][l]["reference_gas_volume_ml"] for l in LOBES])
    frames=report["last_cycle"]["frames"]
    for row in frames:
        m=row["deformation"];target=(np.asarray(row["volume_ml"])-refs)/refs
        residual=np.asarray(m["achieved_voxel_center_volume_fraction"])-target
        if not close(row["volume_change_fraction"],target) or not close(m["target_volume_fraction"],target) or not close(m["residual_fraction"],residual) or not close(m["max_abs_residual_fraction"],np.max(abs(residual))):raise ValueError("Primary geometry/volume consistency mismatch")
    return [compact_frame(f) for f in frames]

def finite(x):
    return type(x) in (float,int) and math.isfinite(x)

def close(x,y,atol=1e-8,rtol=1e-8):
    return np.allclose(x,y,atol=atol,rtol=rtol)

def independent_balance(rows,p,steps):
    """Reconstruct discrete mass, pressure, effort and feedback from published values."""
    b=p["mechanics"];period=b["period_s"];dt=period/steps
    if len(rows)!=steps+1 or not 40<=steps<=200 or steps*b["cycles"]>1000:raise ValueError("Temporal frame budget")
    if any(set(f)!=set(SCALAR_FIELDS+VECTOR_FIELDS) or any(not finite(f[k]) for k in SCALAR_FIELDS) or any(not isinstance(f[k],list) or len(f[k])!=5 or not all(finite(x) for x in f[k]) for k in VECTOR_FIELDS) for f in rows):raise ValueError("Temporal frame structure")
    def array(k):return np.array([f[k] for f in rows],dtype=float)
    t=array("time_s");v=array("volume_ml");q=array("flow_L_s");pleural=array("pleural_pressure_Pa");alv=array("alveolar_pressure_Pa");r=array("effective_resistance_Pa_s_m3");mapped=array("mapped_fraction");trachea=array("pressure_trachea_Pa")
    refs=np.array([b["lobes"][l]["reference_gas_volume_ml"] for l in LOBES]);compliance=np.array([b["lobes"][l]["compliance_ml_Pa"] for l in LOBES]);r0=np.array([b["lobes"][l]["resistance_Pa_s_m3"] for l in LOBES]);effort=np.array([b["lobes"][l]["regional_effort_factor"] for l in LOBES])
    if not close(t,np.arange(steps+1)*dt,atol=1e-9,rtol=0) or np.any(v<=0) or np.any(v>2*refs+1e-7) or np.any(r<=0) or np.any(mapped<=-1):raise ValueError("Temporal frame bounds")
    fraction=p.get("inspiration_fraction",.5);phase=(np.arange(steps+1)%steps)/steps;angle=np.pi*np.where(phase<=fraction,phase/fraction,1+(phase-fraction)/(1-fraction))
    intended=-b["pleural_pressure_swing_Pa"]*(1-np.cos(angle))[:,None]*effort/2
    expected_r=r0*(1+mapped)**(p["feedback"]["length_exponent"]-4*p["feedback"]["radius_exponent"])
    pressure_drop=r*q*.001
    pressure=np.max(np.abs(trachea[:,None]-alv-pressure_drop),axis=1)
    scale=np.maximum.reduce([np.full(len(rows),max(1.,abs(b["airway_opening_pressure_Pa"]))),np.max(abs(alv),axis=1),np.max(abs(pressure_drop),axis=1)])
    discrete=np.diff(v,axis=0)-q[1:]*dt*1000.
    flow_err=np.max(abs(q.sum(axis=1)-array("total_flow_L_s")))
    inspired=np.maximum(q[1:],0).sum(axis=0)*dt*1000;expired=np.maximum(-q[1:],0).sum(axis=0)*dt*1000
    cycle_err=np.max(abs(inspired-expired-(v[-1]-v[0])))
    if (not close(pleural,intended,1e-7) or not close(alv,pleural+(v-refs)/compliance,1e-7) or not close(trachea,b["airway_opening_pressure_Pa"]-b["central_resistance_Pa_s_m3"]*q.sum(axis=1)*.001,1e-7) or not close(r,expected_r,1e-5) or not close(pressure,array("pressure_balance_residual_Pa"),1e-7) or np.any(pressure>2e-5*scale+1e-7) or np.max(abs(discrete))>1e-6 or flow_err>1e-9 or cycle_err>1e-6):raise ValueError("Independent temporal conservation mismatch")
    return {"max_discrete_volume_error_ml":float(np.max(abs(discrete))),"max_flow_sum_error_L_s":float(flow_err),"max_pressure_balance_error_Pa":float(pressure.max()),"max_cycle_balance_error_ml":float(cycle_err),"inspired_ml":dict(zip(LOBES,inspired.tolist())),"expired_ml":dict(zip(LOBES,expired.tolist()))}

def compare(primary,alternate,p):
    """Compare at the coarser exact times, linearly sampling the finer trace."""
    b=p["mechanics"];refs=np.array([b["lobes"][l]["reference_gas_volume_ml"] for l in LOBES])
    coarse,fine=(primary,alternate) if len(primary)<len(alternate) else (alternate,primary)
    tx=np.array([f["time_s"] for f in coarse]);tf=np.array([f["time_s"] for f in fine])
    def delta(k):
        a=np.array([f[k] for f in coarse]);z=np.array([f[k] for f in fine])
        if z.ndim==1:sample=np.interp(tx,tf,z)
        else:sample=np.column_stack([np.interp(tx,tf,z[:,i]) for i in range(z.shape[1])])
        return np.max(abs(a-sample),axis=0),z
    dv,_=delta("volume_ml");dq,flows=delta("flow_L_s");dm,_=delta("mapped_fraction");dp,_=delta("pressure_trachea_Pa")
    # Avoid meaningless relative errors at zero-flow and zero-effort states.
    qscale=np.maximum(np.max(abs(flows),axis=0),refs/1000/b["period_s"]*.01)
    pscale=max(1.,abs(b["airway_opening_pressure_Pa"]),b["pleural_pressure_swing_Pa"])
    lobes={l:{"max_volume_difference_ml":float(dv[i]),"volume_reference_fraction":float(dv[i]/refs[i]),"max_flow_difference_L_s":float(dq[i]),"flow_peak_fraction":float(dq[i]/qscale[i]),"mapped_volume_fraction":float(dm[i])} for i,l in enumerate(LOBES)}
    pressure=float(dp/pscale)
    state="WITHIN_DESCRIPTIVE_TOLERANCE" if pressure<=LIMITS["tracheal_pressure_scale_fraction"] and all(row[k]<=LIMITS[k] for row in lobes.values() for k in ("volume_reference_fraction","flow_peak_fraction","mapped_volume_fraction")) else "TIME_GRID_REVIEW_REQUIRED"
    return {"sample_count":len(coarse),"lobes":lobes,"max_tracheal_pressure_difference_Pa":float(dp),"tracheal_pressure_scale_fraction":pressure,"state":state}

def derive(report,g,solver=None):
    if solver is None:
        from r6_coupled_respiration import mechanics as solver
    p=report["parameters"];b=p["mechanics"];n=b["steps_per_cycle"];other=alternate_steps(p)
    primary=primary_frames(report)
    bal=independent_balance(primary,p,n)
    out={"profile":PROFILE,"lobes_mask_sha256":report["lobes_mask_sha256"],"primary_steps_per_cycle":n,"alternate_steps_per_cycle":other,
        "simulated_cycles":b["cycles"],"period_s":b["period_s"],"thresholds":LIMITS.copy(),"primary_balance":bal,
        "primary_solution_replaced":False,"clinical_validation":False,
        "limitations":["Same research parameters, source geometry, initial state and simulated cycle count; only the integration time grid changes.",
        "Comparisons use the coarser exact time samples and interpolation of the finer trace. Two-grid sensitivity is not an asymptotic convergence proof, error estimate or clinical threshold.",
        "Volume normalized by assumed reference gas volume; flow by finer-run peak absolute flow with a 1% reference-volume/period floor; pressure by max(1 Pa, absolute opening pressure, assumed pleural swing)."]}
    alt=copy.deepcopy(p);alt["mechanics"]["steps_per_cycle"]=other
    try:frames,_=solver(alt,g)
    except ValueError:
        return {**out,"state":"ALTERNATE_RUN_UNAVAILABLE","reason":"ALTERNATE_SOLVER_REJECTED"}
    alternate=[compact_frame(f) for f in frames]
    balance=independent_balance(alternate,p,other);result=compare(primary,alternate,p)
    return {**out,"state":result["state"],"alternate_frames":alternate,"alternate_balance":balance,"comparison":result}

def validate_evidence(e,report):
    """Publication guard: independently reconstruct conservation and comparisons."""
    p=report["parameters"];b=p["mechanics"];n=b["steps_per_cycle"];other=alternate_steps(p)
    if e.get("profile")!=PROFILE or e.get("lobes_mask_sha256")!=report["lobes_mask_sha256"] or e.get("primary_solution_replaced") is not False or e.get("clinical_validation") is not False or e.get("primary_steps_per_cycle")!=n or e.get("alternate_steps_per_cycle")!=other or e.get("simulated_cycles")!=b["cycles"] or e.get("period_s")!=b["period_s"] or e.get("thresholds")!=LIMITS:raise ValueError("Temporal audit lineage or configuration mismatch")
    primary=primary_frames(report)
    def match(a,b):
        if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(match(a[k],b[k]) for k in a)
        if isinstance(a,str):return a==b
        return finite(b) and close(a,b,1e-8,1e-8)
    if not match(independent_balance(primary,p,n),e.get("primary_balance")):raise ValueError("Primary audit mismatch")
    # Link this independent integral to the existing published summary.
    for l in LOBES:
        for key in ("inspired_ml","expired_ml"):
            if not close(e["primary_balance"][key][l],report["last_cycle"]["summary"][l][key],1e-6):raise ValueError("Primary cycle summary mismatch")
    if e.get("state")=="ALTERNATE_RUN_UNAVAILABLE":
        if e.get("reason")!="ALTERNATE_SOLVER_REJECTED" or any(k in e for k in ("alternate_frames","alternate_balance","comparison")):raise ValueError("Invalid unavailable audit")
        return True
    alternate=e["alternate_frames"];balance=independent_balance(alternate,p,other);result=compare(primary,alternate,p)
    if e.get("state")!=result["state"] or not match(balance,e.get("alternate_balance")) or not match(result,e.get("comparison")):raise ValueError("Alternate audit mismatch")
    return True
