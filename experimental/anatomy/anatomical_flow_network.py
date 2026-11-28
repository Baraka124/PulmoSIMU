"""Construct an explicitly reviewed subset of a source-linked anatomical network.
Circular-equivalent Poiseuille resistance is an approximation, not CFD.
"""
import numpy as np
from steady_network_physics import solve

def build(graph,morphometry,selection,*,viscosity_pa_s,density_kg_m3,max_gap_mm):
    if graph.get("schema")!="pulmo.anatomical-branch-graph/1" or morphometry.get("schema")!="pulmo.branch-morphometry/1":
        raise ValueError("Unsupported graph or morphometry")
    if not np.isfinite([viscosity_pa_s,density_kg_m3,max_gap_mm]).all() or not 1e-6<=viscosity_pa_s<=1 or not .01<=density_kg_m3<=2000 or not .1<=max_gap_mm<=50:
        raise ValueError("Explicit physical parameters outside model budget")
    if not isinstance(selection,list) or not selection or len(selection)>10000 or any(type(k) is not int for k in selection) or len(set(selection))!=len(selection):
        raise ValueError("Explicit unique branch selection required")
    branches={b["id"]:b for b in graph["branches"]}
    if len(branches)!=len(graph["branches"]) or not set(selection)<=set(branches):
        raise ValueError("Invalid selected branches")
    xyz=np.asarray(graph["nodes_ras_mm"],dtype=float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():
        raise ValueError("Invalid graph coordinates")
    sections={}
    for s in morphometry["sections"]:sections.setdefault(s["branch_id"],[]).append(s)
    edges=[]
    for k in sorted(selection):
        b=branches[k];i,j=b["start"],b["end"];length=b["length_mm"]
        if b["closed"] or i==j or not 0<=i<len(xyz) or not 0<=j<len(xyz) or not np.isfinite(length) or length<=0:
            raise ValueError("Unsupported closed or invalid branch: "+str(k))
        rows=sorted(sections.get(k,[]),key=lambda s:s["arc_mm"])
        if len(rows)<2 or any(s["status"]!="ESTIMATED" for s in rows):
            raise ValueError("Branch requires at least two valid sections and no invalid samples: "+str(k))
        t=np.array([s["arc_mm"] for s in rows],dtype=float)
        area=np.array([s["area_mm2"] for s in rows],dtype=float)
        if not np.isfinite(t).all() or not np.isfinite(area).all() or np.any(area<=0) or t[0]<0 or t[-1]>length+1e-8 or np.any(np.diff(t)<=0):
            raise ValueError("Invalid section positions or areas")
        t[-1]=min(t[-1],length)
        if np.max(np.diff(np.r_[0,t,length]))>max_gap_mm:
            raise ValueError("Insufficient section coverage for branch: "+str(k))
        # Constant nearest-sample extrapolation to endpoints; piecewise-linear
        # interpolation of resistance per unit length between measured sections.
        rline=8*np.pi*viscosity_pa_s/(area*1e-6)**2
        resistance=float(np.trapezoid(np.r_[rline[0],rline,rline[-1]],np.r_[0,t,length]*1e-3))
        edges.append({"id":k,"start":i,"end":j,"length_mm":float(length),
                      "resistance_Pa_s_m3":resistance,"section_count":len(rows),
                      "minimum_area_mm2":float(area.min()),"maximum_area_mm2":float(area.max()),
                      "endpoint_extrapolation_mm":[float(t[0]),float(length-t[-1])],
                      "max_section_gap_mm":float(np.max(np.diff(np.r_[0,t,length])))})
    return {"edges":edges,"selected_branch_ids":sorted(selection),"excluded_branch_ids":sorted(set(branches)-set(selection)),
            "excluded_node_ids":sorted(set(range(len(xyz)))-{n for e in edges for n in (e["start"],e["end"])}),
            "viscosity_Pa_s":viscosity_pa_s,"density_kg_m3":density_kg_m3,"max_gap_mm":max_gap_mm,
            "model":"circular-equivalent Poiseuille integration using section area; endpoint constant extrapolation",
            "review":"PENDING"}

def simulate(network,pressures_pa,injections_m3_s):
    result=solve(network["edges"],pressures_pa,injections_m3_s)
    geometry={e["id"]:e for e in network["edges"]}
    for e in result["edges"]:
        g=geometry[e["id"]];area=g["minimum_area_mm2"]*1e-6
        diameter=2*np.sqrt(area/np.pi)
        velocity=abs(e["flow_m3_s"])/area
        reynolds=network["density_kg_m3"]*velocity*diameter/network["viscosity_Pa_s"]
        e.update({"peak_sampled_section_mean_speed_m_s":float(velocity),
                  "maximum_sampled_Reynolds_proxy":float(reynolds),
                  "laminar_assumption_review_required":bool(reynolds>=2000)})
    result["limitations"]=["Steady rigid circular-equivalent tube model; no bifurcation losses, turbulence, compliance or gas exchange",
                           "Excluded branches and unsampled anatomy do not contribute flow",
                           "Reynolds proxy is a screening metric, not a flow-regime certification"]
    return result
