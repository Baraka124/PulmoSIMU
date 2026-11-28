"""Deterministic inverse calibration of a small anatomical RC network.
Fit positive group multipliers in log space; local sensitivity is not global identifiability.
"""
import numpy as np
from scipy.optimize import least_squares
from transient_network_physics import simulate

def fit(edges,times_s,pressure_waveforms,compliances,initial_pressures,*,parameters,observations,
        quadratic_losses=None,injection_waveforms=None,max_evaluations=60):
    t=np.asarray(times_s,dtype=float)
    if t.ndim!=1 or not 3<=len(t)<=201 or not 1<=len(edges)<=100:raise ValueError("Bounded inverse experiment required")
    if type(max_evaluations) is not int or not 5<=max_evaluations<=100:raise ValueError("Invalid optimization budget")
    if not isinstance(parameters,list) or not 1<=len(parameters)<=8 or not isinstance(observations,list) or not 1<=len(observations)<=32:
        raise ValueError("Explicit parameter groups and observations required")
    baseline={e["id"]:e["resistance_Pa_s_m3"] for e in edges}
    maps={"resistance":baseline,"compliance":compliances}
    used=set();names=set();lo=[];hi=[];start=[]
    for p in parameters:
        if set(p)!={"name","kind","ids","lower_multiplier","upper_multiplier","initial_multiplier"}:raise ValueError("Explicit parameter group required")
        name=p["name"];kind=p["kind"];ids=p["ids"]
        a,b,c=[p[k] for k in ("lower_multiplier","upper_multiplier","initial_multiplier")]
        if not isinstance(name,str) or not name or len(name)>64 or name in names or kind not in maps or not isinstance(ids,list) or not ids or any(type(i) is not int for i in ids) or len(set(ids))!=len(ids) or not set(ids)<=set(maps[kind]):
            raise ValueError("Invalid parameter group")
        keys={(kind,i) for i in ids}
        if keys&used or not np.isfinite([a,b,c]).all() or not .01<=a<c<b<=100:
            raise ValueError("Overlapping groups or invalid multiplier bounds")
        used|=keys;names.add(name);lo.append(np.log(a));hi.append(np.log(b));start.append(np.log(c))
    base=simulate(edges,t,pressure_waveforms,compliances,initial_pressures,quadratic_losses=quadratic_losses,injection_waveforms=injection_waveforms)
    nodes={int(k):i for i,k in enumerate(base["node_ids"])};branches={int(k):i for i,k in enumerate(base["edge_ids"])}
    kinds={"pressure_Pa":nodes,"flow_m3_s":branches,"compliant_volume_m3":nodes,"external_injection_m3_s":nodes}
    channels=[];seen=set();train_count=0;test_count=0
    for o in observations:
        if set(o)!={"quantity","id","sample_indices","values","sigma","partition"}:raise ValueError("Explicit observed channel and partition required")
        kind=o["quantity"];ident=o["id"];idx=o["sample_indices"];part=o["partition"]
        if kind not in kinds or type(ident) is not int or ident not in kinds[kind] or part not in ("fit","holdout") or not isinstance(idx,list) or not idx or any(type(i) is not int or not 0<=i<len(t) for i in idx) or len(set(idx))!=len(idx):
            raise ValueError("Invalid observation identity")
        if kind=="pressure_Pa" and ident in pressure_waveforms or kind=="compliant_volume_m3" and ident not in compliances or kind=="external_injection_m3_s" and ident not in pressure_waveforms:
            raise ValueError("Observation is prescribed or not a model output")
        keys={(kind,ident,i) for i in idx}
        if seen&keys:raise ValueError("Duplicate observation across partitions")
        seen|=keys
        v=np.asarray(o["values"],dtype=float);sigma=np.asarray(o["sigma"],dtype=float)
        if sigma.ndim==0:sigma=np.full(len(idx),float(sigma))
        if v.shape!=(len(idx),) or sigma.shape!=v.shape or not np.isfinite(v).all() or not np.isfinite(sigma).all() or np.any(sigma<=0):
            raise ValueError("Finite measurements and positive uncertainty scales required")
        channels.append((kind,kinds[kind][ident],np.array(idx),v,sigma,part))
        if part=="fit":train_count+=len(idx)
        else:test_count+=len(idx)
    if not len(parameters)<train_count<=2000 or test_count>2000:raise ValueError("Insufficient fit samples or observation budget exceeded")
    lo=np.array(lo);hi=np.array(hi);calls=0
    def forward(z):
        nonlocal calls
        calls+=1
        e=[dict(v) for v in edges];c=dict(compliances);byid={v["id"]:v for v in e}
        for p,m in zip(parameters,np.exp(z)):
            for i in p["ids"]:
                if p["kind"]=="resistance":byid[i]["resistance_Pa_s_m3"]=baseline[i]*m
                else:c[i]=compliances[i]*m
        return simulate(e,t,pressure_waveforms,c,initial_pressures,quadratic_losses=quadratic_losses,injection_waveforms=injection_waveforms)
    def residual(result,part):
        return np.concatenate([(result[k][i,j]-v)/s for k,j,i,v,s,p in channels if p==part]) if any(c[-1]==part for c in channels) else np.empty(0)
    def fun(z):return residual(forward(z),"fit")
    def jac(z):
        columns=[]
        for j in range(len(z)):
            a=z.copy();b=z.copy();a[j]=max(lo[j],z[j]-1e-4);b[j]=min(hi[j],z[j]+1e-4)
            columns.append((fun(b)-fun(a))/(b[j]-a[j]))
        return np.column_stack(columns)
    initial=np.array(start);before=fun(initial)
    result=least_squares(fun,initial,jac=jac,bounds=(lo,hi),method="trf",max_nfev=max_evaluations,ftol=1e-9,xtol=1e-9,gtol=1e-9)
    if not result.success:raise ValueError("Inverse optimization did not converge: "+str(result.message))
    final=forward(result.x);train=residual(final,"fit");hold=residual(final,"holdout")
    sensitivity=jac(result.x);sv=np.linalg.svd(sensitivity,compute_uv=False)
    rank=int(np.count_nonzero(sv>max(sv[0]*1e-6,1e-8)))
    condition=float(sv[0]/sv[-1]) if sv[-1]>1e-12 else None
    active=np.flatnonzero((result.x-lo<1e-5)|(hi-result.x<1e-5))
    estimates=[]
    for p,z in zip(parameters,result.x):
        estimates.append({"name":p["name"],"kind":p["kind"],"multiplier":float(np.exp(z)),
            "estimated_SI_values":{str(i):float(maps[p["kind"]][i]*np.exp(z)) for i in p["ids"]}})
    comparisons=[]
    for o,(k,j,i,v,s,part) in zip(observations,channels):
        pred=final[k][i,j]
        comparisons.append({"quantity":k,"id":o["id"],"partition":part,"sample_indices":i.tolist(),
            "observed":v.tolist(),"predicted":pred.tolist(),"residual":(pred-v).tolist(),"sigma":s.tolist()})
    report={"schema":"pulmo.inverse-network-physiology/1","estimates":estimates,
        "fit_samples":train_count,"holdout_samples":test_count,"initial_weighted_RMSE":float(np.sqrt(np.mean(before**2))),
        "fit_weighted_RMSE":float(np.sqrt(np.mean(train**2))),"holdout_weighted_RMSE":float(np.sqrt(np.mean(hold**2))) if len(hold) else None,
        "local_sensitivity_singular_values":sv.tolist(),"local_sensitivity_rank":rank,"parameter_count":len(parameters),
        "local_condition_number":condition,"active_bound_parameters":[parameters[i]["name"] for i in active],
        "identifiability_review_required":bool(rank<len(parameters) or len(active)>0 or sv[-1]<1 or (condition is not None and condition>1e4)),
        "forward_evaluations":calls,"optimizer_status":int(result.status),"forward_quality":final.pop("quality"),
        "comparisons":comparisons,"limitations":["Local weighted log-parameter sensitivities, not proof of unique parameters",
          "Observation scales are supplied, not inferred measurement uncertainty","Holdout samples from same experiment are not independent clinical validation",
          "No global uncertainty intervals, model discrepancy correction or patient-specific calibration certification"]}
    final["weighted_fit_sensitivity"]=sensitivity
    return final,report
