"""Bounded deterministic sensitivity and source-coordinate numerical field review."""
import copy
import json
from pathlib import Path
import tempfile
import numpy as np
from computational_assets import file_hash
from hosted_coupled import execute

def write(p,v):
    p.write_text(json.dumps(v,allow_nan=False,separators=(",",":")))

def field(x,v,quantity,unit,time_s=None,location="nodes"):
    x=np.asarray(x,dtype=float);v=np.asarray(v,dtype=float)
    if x.ndim!=2 or x.shape[1]!=3 or v.shape!=(len(x),) or not 0<len(x)<=20000 or not np.isfinite(x).all() or not np.isfinite(v).all():
        raise ValueError("Invalid bounded numerical field")
    return {"quantity":quantity,"unit":unit,"location":location,"time_s":time_s,"positions_RAS_mm":x.tolist(),
            "values":v.tolist(),"range":[float(v.min()),float(v.max())],"sample_count":len(v)}

def summarize_fields(out,mode):
    out=Path(out)
    names={"fluid_fem":"stokes-fields.npz","transient_fem":"transient-fem-fields.npz","linear_solid":"elastic-fields.npz",
           "hyperelastic_solid":"hyperelastic-fields.npz","coupled_fsi":"coupled-fields.npz"}
    if mode not in names:return
    source=out/names[mode];items=[];temporal=None
    with np.load(source,allow_pickle=False) as z:
        if mode in ("fluid_fem","transient_fem"):
            x=z["nodes_RAS_mm"];p=z["node_pressure_Pa"];u=z["node_velocity_RAS_m_s"];time=None
            if mode=="transient_fem":
                times=np.asarray(z["times_s"],dtype=float)
                if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or times[0]<0 or np.any(np.diff(times)<=0) or p.shape!=(len(times),len(x)) or u.shape!=(len(times),len(x),3):
                    raise ValueError("Invalid transient solver history")
                # Retain exact solved snapshots, including both endpoints. Bound JSON size.
                count=min(len(times),12,max(2,100000//max(1,2*len(x))))
                indices=np.linspace(0,len(times)-1,count,dtype=int)
                pressure=p[indices];speed=np.linalg.norm(u[indices],axis=2)
                if not np.isfinite(pressure).all() or not np.isfinite(speed).all():raise ValueError("Nonfinite transient history")
                temporal={"schema":"pulmo.hosted-field-time/1","solved_count":len(times),"indices":indices.tolist(),"times_s":times[indices].tolist(),
                          "pressure_Pa":pressure.tolist(),"speed_m_s":speed.tolist(),"interpolation":False}
                time=float(times[-1]);p=p[-1];u=u[-1]
            items=[field(x,p,"Pressure","Pa",time),field(x,np.linalg.norm(u,axis=1),"Speed","m/s",time)]
        elif mode in ("linear_solid","hyperelastic_solid"):
            x=z["nodes_RAS_mm"];u=z["node_displacement_RAS_mm"];t=z["tetrahedra"]
            if mode=="linear_solid":vm=z["element_von_mises_Pa"]
            else:
                s=z["element_cauchy_stress_Pa"];dev=s-np.trace(s,axis1=1,axis2=2)[:,None,None]*np.eye(3)/3;vm=np.sqrt(1.5*np.sum(dev**2,axis=(1,2)))
            items=[field(x+u,np.linalg.norm(u,axis=1),"Displacement","mm"),field((x+u)[t].mean(axis=1),vm,"Von Mises stress","Pa",location="element centroids")]
        else:
            x=z["fluid_nodes_deformed_RAS_mm"];u=z["fluid_node_velocity_RAS_m_s"];p=z["fluid_node_pressure_Pa"]
            y=z["solid_nodes_deformed_RAS_mm"];d=z["solid_node_displacement_RAS_mm"]
            items=[field(x,p,"Fluid pressure","Pa"),field(x,np.linalg.norm(u,axis=1),"Fluid speed","m/s"),field(y,np.linalg.norm(d,axis=1),"Solid displacement","mm")]
    result={"schema":"pulmo.hosted-field-review/1","mode":mode,"source_asset":source.name,
           "source_sha256":file_hash(source),"coordinate_units":"mm","fields":items,"review":"PENDING","clinical_navigation_allowed":False,
           "interpretation":"Computed nodal/element samples, not interpolated contours; fields represent final solved time, optional temporal history contains exact selected solver snapshots."}
    if temporal is not None:result["temporal"]=temporal
    write(out/"field-review.json",result)

def sensitivity(parent,out,cfg):
    parent=Path(parent);out=Path(out)
    if set(cfg)!={"baseline","parameter","lower","upper","operator_range_attested"} or cfg["operator_range_attested"] is not True:raise ValueError("Explicit sensitivity range required")
    key=cfg["parameter"];base=cfg["baseline"];lo=cfg["lower"];hi=cfg["upper"]
    if key not in ("young_modulus_Pa","poisson_ratio","viscosity_Pa_s","density_kg_m3") or not isinstance(base,dict):raise ValueError("Unsupported parameter")
    center=base.get(key)
    if any(type(x) not in (int,float) for x in (lo,center,hi)) or not np.isfinite([lo,center,hi]).all() or not lo<center<hi:raise ValueError("Range must bracket baseline")
    prep=parent/"coupled-preparation.json";digest=file_hash(prep);out.mkdir()
    rows=[]
    with tempfile.TemporaryDirectory(prefix=".sensitivity-",dir=out.parent) as tmp:
        for i,value in enumerate((lo,center,hi)):
            p=copy.deepcopy(base);p[key]=value
            folder=Path(tmp)/str(i)
            result=execute("coupled_fsi",parent,folder,p)
            with np.load(folder/"coupled-fields.npz",allow_pickle=False) as z:
                u=z["solid_node_displacement_RAS_mm"];stress=z["solid_element_linear_stress_Pa"];dev=stress-np.trace(stress,axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
                vm=np.sqrt(1.5*np.sum(dev*dev,axis=(1,2)))
            q=result["quality"]["iterations"][-1]
            rows.append({"value":value,"peak_displacement_mm":float(np.linalg.norm(u,axis=1).max()),"peak_von_mises_Pa":float(vm.max()),
                         "interface_residual_mm":q["interface_displacement_residual_mm"],"patch_fluxes_m3_s":q["patch_fluxes_m3_s"],
                         "run_manifest_sha256":file_hash(folder/"fsi-experiment.json")})
    if file_hash(prep)!=digest:raise ValueError("Preparation changed")
    write(out/"experiment.json",cfg)
    write(out/"sensitivity.json",{"schema":"pulmo.hosted-fsi-sensitivity/1","preparation_sha256":digest,"parameter":key,
        "runs":rows,"runs_completed":len(rows),"uncertainty_certified":False,"review":"PENDING","clinical_navigation_allowed":False,
        "assets":{"experiment.json":{"sha256":file_hash(out/"experiment.json"),"bytes":(out/"experiment.json").stat().st_size}},
        "limitations":["Three deterministic runs with fixed geometry; no probability or confidence interval.","Individual run fields are temporary; summary and run manifest digests retained."]})
