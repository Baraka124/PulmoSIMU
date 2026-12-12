"""R5 diagnostics and conservative display-only topology checks."""
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def component_audit(p,q,f):
    """Measure each face-connected component separately; no global cancellation."""
    f=np.asarray(f)
    e=f[:,[0,1,1,2,2,0]].reshape(-1,2)
    order=np.lexsort((np.maximum(e[:,0],e[:,1]),np.minimum(e[:,0],e[:,1])))
    key=np.sort(e[order],axis=1)
    starts=np.r_[0,np.flatnonzero(np.any(key[1:]!=key[:-1],axis=1))+1]
    count=np.diff(np.r_[starts,len(key)])
    pairs=starts[count==2]
    first,second=order[pairs],order[pairs+1]
    orientation=int(np.count_nonzero(e[first,0]==e[second,0]))
    graph=coo_matrix((np.ones(len(first)),(first//3,second//3)),shape=(len(f),len(f))).tocsr()
    n,labels=connected_components(graph,directed=False)
    # Stable per-component origins for signed volume.
    origin=np.zeros((n,3))
    np.add.at(origin,labels,p[f[:,0]])
    origin/=np.bincount(labels,minlength=n)[:,None]
    def volumes(x):
        t=x[f]-origin[labels,None,:]
        v=np.einsum("ij,ij->i",t[:,0],np.cross(t[:,1],t[:,2]))/6
        return np.bincount(labels,weights=v,minlength=n)
    v0,v1=volumes(p),volumes(q)
    drift=abs(v1-v0)/np.maximum(abs(v0),1e-12)
    return {"components":int(n),"inconsistent_orientation_edges":orientation,
        "non_two_incidence_edges":int(np.count_nonzero(count!=2)),
        "max_component_volume_drift_fraction":float(drift.max()),
        "component_orientation_preserved":bool(np.all(v0*v1>0)),
        "component_guard_pass":bool(np.all(count==2) and orientation==0 and np.all(v0*v1>0) and np.all(drift<=.02))}

def mask_diagnostics(mask):
    m=np.asarray(mask,dtype=bool)
    n=int(np.count_nonzero(m))
    if not n:return {"source_voxels":0,"source_state":"SOURCE_LABEL_ABSENT"}
    return {"source_voxels":n,"source_state":"SOURCE_LABEL_PRESENT"}

def preview_lobe(mask,affine,face_budget):
    """Recover a source-backed *display-only* lobe under an explicit face cap.
    Native masks and native scientific artifacts are not changed.
    """
    from skimage.measure import marching_cubes
    from surface_topology import topology
    from r5_volume_surface import field
    v,b,meta=field(mask,affine,target_mm=1.)
    # Coarsening of the display grid is an explicitly marked approximation.
    source_components=int(ndi.label(mask,structure=ndi.generate_binary_structure(3,1))[1])
    for step in (1,2,3,4):
        try:p,f,_,_=marching_cubes(v,0.,step_size=step,allow_degenerate=False,method="lewiner")
        except (ValueError,RuntimeError):continue
        if not 0<len(f)<=face_budget:continue
        p=p.astype(float)@b[:3,:3].T+b[:3,3];f=f.astype(np.int32)
        t=p[f]-p.mean(axis=0)
        if np.einsum("ij,ij->i",t[:,0],np.cross(t[:,1],t[:,2])).sum()<0:f=f[:,[0,2,1]]
        try:q=topology(p,f)
        except ValueError:continue
        native_volume=float(np.count_nonzero(mask)*abs(np.linalg.det(np.asarray(affine)[:3,:3])))
        volume=q["signed_volume_mm3"]
        drift=abs(volume-native_volume)/native_volume if volume is not None else None
        if not q["closed_oriented_edge_vertex_manifold"] or q["face_components"]!=source_components or drift is None or drift>.05:continue
        return p,f,{**meta,"state":"DISPLAY_ONLY_RECOVERY","step_size":step,"source_components_6":source_components,
           "mask_volume_drift_fraction":drift,"topology":q,"scientific_geometry_available":False,
           "self_intersections_assessed":False,"clinical_validation":False}
    raise ValueError("No guarded display-only recovery")
