"""Bounded physical-space display surface extraction from immutable binary masks."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

MAX_GRID=8_000_000
MAX_FACES=600_000

def field(mask, affine, *, target_mm=None, budget=MAX_GRID):
    """Crop, pad and interpolate a signed distance field on a metric grid.
    The input affine maps voxel centers to RAS millimetres. No inferred labels.
    """
    m=np.asarray(mask)
    a=np.asarray(affine,dtype=float)
    if m.ndim!=3 or not m.size or m.size>60_000_000 or not np.all((m==0)|(m==1)) or not m.any():
        raise ValueError("Nonempty bounded binary mask required")
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]):
        raise ValueError("Invalid affine")
    s=np.linalg.norm(a[:3,:3],axis=0)
    if np.any(s<.1) or np.any(s>10) or not np.allclose((a[:3,:3]/s).T@(a[:3,:3]/s),np.eye(3),atol=1e-5,rtol=0):
        raise ValueError("Orthogonal metric grid required")
    if type(budget)!=int or not 1<=budget<=MAX_GRID:raise ValueError("Grid budget")
    target=float(max(s.min(),.75) if target_mm is None else target_mm)
    if not np.isfinite(target) or not .1<=target<=10:raise ValueError("Target spacing")
    bounds=[]
    for k in range(3):
        occupied=np.flatnonzero(np.any(m,axis=tuple(i for i in range(3) if i!=k)))
        bounds.append((int(occupied[0]),int(occupied[-1])+1))
    start=np.array([lo-1 for lo,hi in bounds])
    cropped=np.pad(m[tuple(slice(lo,hi) for lo,hi in bounds)].astype(bool),1)
    if cropped.size>budget:raise ValueError("Native crop exceeds display budget")
    extent=(np.array(cropped.shape)-1)*s
    # Never coarsen native axes; if an isotropic target exceeds budget,
    # progressively reduce upsampling rather than invent resolution.
    for _ in range(32):
        steps=np.maximum(1,np.ceil(extent/np.minimum(s,target)).astype(int))
        dims=steps+1
        if int(np.prod(dims,dtype=np.int64))<=budget:break
        target*=1.25
    else:raise ValueError("Resampling grid budget")
    effective=extent/steps
    d=ndi.distance_transform_edt(cropped,sampling=s).astype(np.float32)
    d-=ndi.distance_transform_edt(~cropped,sampling=s).astype(np.float32)
    out=ndi.affine_transform(d,np.diag(effective/s),output_shape=tuple(dims),
        order=1,mode="nearest",prefilter=False)
    b=a.copy();b[:3,:3]=a[:3,:3]@np.diag(effective/s);b[:3,3]=a[:3,:3]@start+a[:3,3]
    meta={"native_spacing_mm":s.tolist(),"display_spacing_mm":effective.tolist(),"display_grid":dims.tolist(),
          "source_crop_origin_ijk":start.tolist(),"interpolation":"linear signed Euclidean distance",
          "new_acquisition_information":False,"source_boundary_contact":any(lo==0 or hi==m.shape[k] for k,(lo,hi) in enumerate(bounds))}
    return out,b,meta

def candidate(mask,affine,native_vertices,native_faces,native_quality,*,face_budget=MAX_FACES):
    """Zero isosurface with conservative topology and displacement guards.
    Nearest-vertex distances are sampling indicators, not exact surface Hausdorff distances.
    """
    from skimage.measure import marching_cubes
    from surface_topology import topology
    v,b,audit=field(mask,affine)
    p,f,_,_=marching_cubes(v,0.,allow_degenerate=False,method="lewiner")
    if not 0<len(f)<=face_budget:raise ValueError("Display surface face budget")
    p=p.astype(float)@b[:3,:3].T+b[:3,3];f=f.astype(np.int32)
    t=p[f]-p.mean(axis=0)
    if np.einsum("ij,ij->i",t[:,0],np.cross(t[:,1],t[:,2])).sum()<0:f=f[:,[0,2,1]]
    q=topology(p,f)
    keys=("face_components","euler_characteristic","closed_oriented_edge_vertex_manifold")
    topology_ok=q["closed_oriented_edge_vertex_manifold"] and all(q[k]==native_quality[k] for k in keys)
    nv=native_quality["signed_volume_mm3"];cv=q["signed_volume_mm3"]
    drift=abs(cv-nv)/nv if nv and nv>0 and cv is not None else None
    d1=cKDTree(native_vertices).query(p)[0];d2=cKDTree(p).query(native_vertices)[0]
    maxd=float(max(d1.max(),d2.max())); limit=float(np.linalg.norm(audit["native_spacing_mm"]))
    accepted=bool(topology_ok and drift is not None and drift<=.02 and maxd<=limit)
    audit.update(state="DISPLAY_CANDIDATE" if accepted else "NATIVE_FALLBACK",method="metric SDF zero isosurface",
         topology_signature_matches=bool(topology_ok),candidate_volume_drift_fraction=drift,
         symmetric_nearest_vertex_max_mm=maxd,symmetric_nearest_vertex_p95_mm=float(max(np.percentile(d1,95),np.percentile(d2,95))),
         nearest_vertex_guard_mm=limit,candidate_faces=len(f),self_intersections_assessed=False,clinical_validation=False,
         scientific_geometry_replaced=False)
    return (p,f,audit) if accepted else (native_vertices,native_faces,audit)
