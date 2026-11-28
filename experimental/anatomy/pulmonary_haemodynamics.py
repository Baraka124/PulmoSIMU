"""Pulsatile regional vascular RC network with explicit RCR terminal impedance.
No inferred cardiac output, distal bed, compliance, perfusion or clinical diagnosis.
"""
import numpy as np
from transient_network_physics import simulate

def run(network,times_s,*,inlet_node,pressure_waveform_Pa=None,flow_waveform_m3_s=None,outlets,quadratic_losses=None):
    edges=[dict(e) for e in network["edges"]]
    if not edges or len(edges)>8000:raise ValueError("Bounded vascular network required")
    nodes={n for e in edges for n in (e["start"],e["end"])}
    if type(inlet_node) is not int or inlet_node not in nodes or (pressure_waveform_Pa is None)==(flow_waveform_m3_s is None):
        raise ValueError("Choose exactly one explicit inlet pressure or flow waveform")
    degree={n:0 for n in nodes}
    for e in edges:
        degree[e["start"]]+=1;degree[e["end"]]+=1
    terminals={n for n,d in degree.items() if d==1}
    if inlet_node not in terminals or not isinstance(outlets,dict) or not outlets or set(outlets)!=terminals-{inlet_node}:
        raise ValueError("Every other terminal must have an explicit Windkessel outlet")
    # Require one connected selected vascular network, not unrelated independent beds.
    adjacency={n:set() for n in nodes}
    for e in edges:adjacency[e["start"]].add(e["end"]);adjacency[e["end"]].add(e["start"])
    seen={inlet_node};stack=[inlet_node]
    while stack:
        for j in adjacency[stack.pop()]-seen:seen.add(j);stack.append(j)
    if seen!=nodes:raise ValueError("Selected vascular network is disconnected")
    t=np.asarray(times_s,dtype=float)
    if t.ndim!=1 or not 2<=len(t)<=10001 or not np.isfinite(t).all() or t[0]!=0 or np.any(np.diff(t)<1e-5) or t[-1]>300:
        raise ValueError("Bounded explicit time grid required")
    next_node=max(nodes)+1;next_edge=max(e["id"] for e in edges)+1
    native_count=len(edges);pressures={};injections={};compliances={};initial={};mapping=[]
    if pressure_waveform_Pa is not None:pressures[inlet_node]=pressure_waveform_Pa
    else:injections[inlet_node]=flow_waveform_m3_s
    for terminal,cfg in sorted(outlets.items()):
        if type(terminal) is not int or not isinstance(cfg,dict) or set(cfg)!={"proximal_resistance_Pa_s_m3","distal_resistance_Pa_s_m3","compliance_m3_Pa","initial_pressure_Pa","reservoir_pressure_Pa"}:
            raise ValueError("Explicit RCR parameters required")
        rp,rd,c,p0,pr=[cfg[k] for k in ("proximal_resistance_Pa_s_m3","distal_resistance_Pa_s_m3","compliance_m3_Pa","initial_pressure_Pa","reservoir_pressure_Pa")]
        if not np.isfinite([rp,rd,c,p0,pr]).all() or not 1e-3<=rp<=1e20 or not 1e-3<=rd<=1e20 or not 1e-15<=c<=.01 or max(abs(p0),abs(pr))>1e7:
            raise ValueError("Invalid RCR parameters")
        capacitor=next_node;reservoir=next_node+1;next_node+=2
        ep=next_edge;ed=next_edge+1;next_edge+=2
        edges.extend([{"id":ep,"start":terminal,"end":capacitor,"resistance_Pa_s_m3":rp},
                      {"id":ed,"start":capacitor,"end":reservoir,"resistance_Pa_s_m3":rd}])
        pressures[reservoir]=np.full(len(t),pr);compliances[capacitor]=c;initial[capacitor]=p0
        mapping.append({"terminal_node":terminal,"capacitor_node":capacitor,"reservoir_node":reservoir,"proximal_edge":ep,"distal_edge":ed})
    losses={} if quadratic_losses is None else quadratic_losses
    if not set(losses)<={e["id"] for e in edges[:native_count]}:raise ValueError("Quadratic loss must reference a native branch")
    result=simulate(edges,t,pressures,compliances,initial,quadratic_losses=losses,injection_waveforms=injections)
    ni={int(k):i for i,k in enumerate(result["node_ids"])};ei={int(k):i for i,k in enumerate(result["edge_ids"])}
    P=result["pressure_Pa"];Q=result["flow_m3_s"];V=result["compliant_volume_m3"];ext=result["external_injection_m3_s"]
    dt=np.diff(t);duration=t[-1]-t[0]
    inlet=ext[:,ni[inlet_node]]
    distal=np.column_stack([Q[:,ei[r["distal_edge"]]] for r in mapping])
    proximal=np.column_stack([Q[:,ei[r["proximal_edge"]]] for r in mapping])
    storage=np.column_stack([V[:,ni[r["capacitor_node"]]] for r in mapping])
    # Backward Euler interval accounting, consistent with time integration.
    dv=np.diff(storage,axis=0)
    residual=(proximal[1:]-distal[1:])*dt[:,None]-dv
    global_res=(inlet[1:]-distal[1:].sum(axis=1))*dt-dv.sum(axis=1)
    scale=max(float(np.abs(inlet[1:]*dt).sum()),float(np.abs(distal[1:]*dt[:,None]).sum()),1e-15)
    if np.max(np.abs(global_res))>1e-8*scale+1e-12 or np.max(np.abs(residual))>1e-8*scale+1e-12:raise ValueError("Vascular volume accounting failed")
    signed_vol=(distal[1:]*dt[:,None]).sum(axis=0)
    mean_pressure=float(P[1:,ni[inlet_node]]@dt/duration)
    mean_inflow=float(inlet[1:]@dt/duration)
    out=[]
    for j,r in enumerate(mapping):
        out.append({**r,"mean_distal_flow_m3_s":float(signed_vol[j]/duration),
            "net_distal_volume_m3":float(signed_vol[j]),"storage_volume_change_m3":float(storage[-1,j]-storage[0,j]),
            "net_distal_flow_fraction":float(signed_vol[j]/signed_vol.sum()) if np.all(signed_vol>=0) and signed_vol.sum()>1e-15 else None})
    native_ids=[e["id"] for e in edges[:native_count]]
    report={"schema":"pulmo.pulmonary-haemodynamics/1","inlet_node":inlet_node,
       "inlet_mode":"pressure" if pressure_waveform_Pa is not None else "flow","duration_s":float(duration),
       "mean_inlet_pressure_Pa":mean_pressure,"inlet_pulse_pressure_Pa":float(np.ptp(P[:,ni[inlet_node]])),
       "mean_inlet_flow_m3_s":mean_inflow,"net_inlet_volume_m3":float(mean_inflow*duration),
       "terminal_beds":out,"native_branch_ids":native_ids,"max_step_global_volume_residual_m3":float(np.max(np.abs(global_res))),
       "max_step_terminal_volume_residual_m3":float(np.max(np.abs(residual))),"network_quality":result.pop("quality"),
       "model":"rigid circular-equivalent vascular resistances, explicit three-element RCR terminal beds",
       "limitations":["No distributed wave propagation, blood inertance or non-Newtonian rheology",
          "Terminal flow fractions are modelled outlet allocation, not measured lung perfusion",
          "No inferred arterial-venous connectivity, cardiac chamber model or pulmonary hypertension diagnosis",
          "Time averages span supplied interval; periodic steady state not asserted"]}
    result.update(inlet_flow_m3_s=inlet,terminal_proximal_flow_m3_s=proximal,terminal_distal_flow_m3_s=distal,terminal_storage_volume_m3=storage,
                  terminal_node_ids=np.array([r["terminal_node"] for r in mapping],dtype=np.int64))
    return result,report
