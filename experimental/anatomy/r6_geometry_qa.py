"""R6 display recovery and bounded numerical surface indicators; not clinical validation."""
import numpy as np
from scipy.spatial import cKDTree

LOBES=("LUL","LLL","RUL","RML","RLL")

def recover_lobes(layers,masks,report,affine,total_cap,layer_cap,preview):
    """Atomic budget redistribution among lobes only; preserve vascular/airway meshes."""
    by_name={name:(p,f) for name,p,f in layers}
    source={name:mask for name,mask in masks}
    missing=[n for n in LOBES if n not in by_name and n in source
             and report.get(n,{}).get("reason")=="NATIVE_FACE_BUDGET"]
    audit={"state":"NOT_NEEDED","missing_budget_lobes":missing,"recovered":[]}
    if not missing:return layers,audit
    fixed=[item for item in layers if item[0] not in LOBES]
    targets=[n for n in LOBES if n in by_name or n in missing]
    budget=min(layer_cap,(total_cap-sum(len(f) for _,_,f in fixed))//len(targets))
    audit["per_lobe_face_budget"]=budget
    if budget<=0:return layers,{**audit,"state":"INSUFFICIENT_BUDGET"}
    proposed=[]; updates={}
    for n in targets:
        if n in by_name and len(by_name[n][1])<=budget:
            proposed.append((n,*by_name[n]));continue
        if n in by_name and (report[n].get('display_refinement',{}).get('interface_pinned_vertices',0) or report[n].get('display_refinement',{}).get('acquisition_pinned_vertices',0)):
            return layers,{**audit,'state':'GUARDED_REALLOCATION_FAILED','failed_lobe':n,'reason':'PINNED_BOUNDARY_REQUIRES_NATIVE_CONNECTIVITY'}
        try:
            p,f,q=preview(source[n],affine,budget)
            if not 0<len(f)<=budget:raise ValueError("Invalid preview budget")
        except (ValueError,RuntimeError,MemoryError):
            return layers,{**audit,"state":"GUARDED_REALLOCATION_FAILED","failed_lobe":n}
        proposed.append((n,p,f));updates[n]={**q,"budget_redistributed":True,"interface_preservation_validated":False,
            "scientific_geometry_available":report[n].get("state")!="BLOCKED",
            "scientific_geometry_replaced":False}
    result=fixed+proposed
    if sum(len(f) for _,_,f in result)>total_cap:
        return layers,{**audit,"state":"TOTAL_CAP_EXCEEDED"}
    for n,q in updates.items():report[n]["display_refinement"]=q
    return result,{**audit,"state":"RECOVERED","recovered":missing}

def _samples(p,f,limit):
    p=np.asarray(p,dtype=float);f=np.asarray(f)
    if not len(p) or not len(f) or not np.isfinite(p).all():raise ValueError("Invalid mesh")
    # Deterministic area-weighted face sampling; includes triangle interiors.
    t=p[f];area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
    cumulative=np.cumsum(area)
    if cumulative[-1]<=0:raise ValueError("Zero mesh area")
    count=min(limit,len(f))
    idx=np.searchsorted(cumulative,(np.arange(count)+.5)*cumulative[-1]/count)
    return t[idx].mean(axis=1)

def sampled_surface_audit(native_p,native_f,display_p,display_f,limit=4096):
    """Sampled centroid-to-opposite-vertex upper-bound indicator, never Hausdorff."""
    if not 1<=limit<=16384:raise ValueError("Sample cap")
    a=_samples(native_p,native_f,limit);b=_samples(display_p,display_f,limit)
    d1=cKDTree(display_p).query(a)[0];d2=cKDTree(native_p).query(b)[0]
    return {"state":"SAMPLED_INDICATOR","native_samples":len(a),"display_samples":len(b),
            "native_to_display_p95_upper_mm":float(np.percentile(d1,95)),
            "display_to_native_p95_upper_mm":float(np.percentile(d2,95)),
            "sampled_max_upper_mm":float(max(d1.max(),d2.max())),
            "exact_hausdorff":False,"self_intersections_assessed":False,
            "clinical_validation":False}
