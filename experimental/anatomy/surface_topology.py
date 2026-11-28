"""Audits closed triangular surfaces; no automatic topology repair."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

MAX_FACES=600_000

def topology(vertices,triangles):
    p=np.asarray(vertices,dtype=np.float64);f=np.asarray(triangles)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or not len(p) or f.ndim!=2 or f.shape[1]!=3 or not 1<=len(f)<=MAX_FACES or not np.issubdtype(f.dtype,np.integer) or np.any(f<0) or np.any(f>=len(p)):
        raise ValueError("Valid bounded triangular mesh required")
    f=f.astype(np.int64,copy=False)
    if np.any((f[:,0]==f[:,1])|(f[:,1]==f[:,2])|(f[:,2]==f[:,0])):
        raise ValueError("Repeated triangle vertex")
    if len(np.unique(np.sort(f,axis=1),axis=0))!=len(f):raise ValueError("Duplicate triangle")
    used=np.unique(f)
    tri=p[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    areas=np.linalg.norm(cross,axis=1)/2
    if np.any(areas<=1e-12):raise ValueError("Degenerate triangle")
    # Edge incidences and orientation; rows correspond to directed triangle edges.
    e=f[:,[0,1,1,2,2,0]].reshape(-1,2)
    order=np.lexsort((np.maximum(e[:,0],e[:,1]),np.minimum(e[:,0],e[:,1])))
    es=e[order];keys=np.sort(es,axis=1)
    starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1]
    counts=np.diff(np.r_[starts,len(keys)])
    pair=starts[counts==2]
    first=order[pair];second=order[pair+1]
    orientation_bad=int(np.count_nonzero(es[pair,0]==es[pair+1,0]))
    # Face adjacency through edges; nonmanifold edges join all incident faces.
    repeated=np.repeat(starts,counts)
    other=np.arange(len(keys));keep=other!=repeated
    left=order[repeated[keep]]//3;right=order[other[keep]]//3
    def components(n,l,r):
        mat=coo_matrix((np.ones(len(l),dtype=np.uint8),(l,r)),shape=(n,n)).tocsr()
        return connected_components(mat,directed=False)
    nc,labels=components(len(f),left,right)
    # On an edge-manifold mesh, each vertex link must be one connected fan.
    # Link corners of neighboring faces at their shared endpoints.
    ca=first;cb=second
    l0=ca; l1=(ca//3)*3+(ca%3+1)%3
    r0=cb; r1=(cb//3)*3+(cb%3+1)%3
    same=e[ca,0]==e[cb,0]
    _,fan=components(3*len(f),np.r_[l0,l1],np.r_[np.where(same,r0,r1),np.where(same,r1,r0)])
    fan_pairs=np.unique(np.column_stack((f.ravel(),fan)),axis=0)
    _,fan_counts=np.unique(fan_pairs[:,0],return_counts=True)
    singular=int(np.count_nonzero(fan_counts>1))
    closed=bool(np.all(counts==2) and orientation_bad==0 and singular==0)
    center=p[used].mean(axis=0);t=tri-center
    signed=float(np.einsum("ij,ij->i",t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)
    chi=int(len(used)-len(starts)+len(f))
    return {"vertices_used":int(len(used)),"faces":len(f),"edges":len(starts),"face_components":int(nc),
       "euler_characteristic":chi,"boundary_edges":int(np.count_nonzero(counts==1)),
       "nonmanifold_edges":int(np.count_nonzero(counts>2)),"inconsistent_orientation_edges":orientation_bad,
       "disconnected_vertex_fans":singular,"closed_oriented_edge_vertex_manifold":closed,
       "total_genus_if_closed":float(nc-chi/2) if closed else None,"surface_area_mm2":float(areas.sum()),
       "signed_volume_mm3":signed if closed else None,
       "limitations":["No self-intersection test","Manifold audit is not proof of anatomical fidelity"]}

def reconstruct(mask,affine):
    m=np.asarray(mask);a=np.asarray(affine,dtype=float)
    if m.ndim!=3 or min(m.shape)<3 or m.size>2_000_000 or not np.all((m==0)|(m==1)) or not m.any():
        raise ValueError("Bounded nonempty binary mask required")
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]) or abs(np.linalg.det(a[:3,:3]))<1e-8:
        raise ValueError("Invalid affine")
    v,f,_,_=marching_cubes(np.pad(m.astype(np.uint8),1),.5,allow_degenerate=False,method="lewiner")
    p=(v-1)@a[:3,:3].T+a[:3,3]
    f=f.astype(np.int32)
    # Orient using the signed enclosed volume; nested cavity winding retained.
    t=p[f]-p.mean(axis=0)
    if np.einsum("ij,ij->i",t[:,0],np.cross(t[:,1],t[:,2])).sum()<0:f=f[:,[0,2,1]]
    q=topology(p,f)
    count=int(np.count_nonzero(m));vol=count*abs(float(np.linalg.det(a[:3,:3])))
    q.update(mask_volume_mm3=vol,mask_components_6=int(ndi.label(m,structure=ndi.generate_binary_structure(3,1))[1]),
       mesh_minus_mask_volume_fraction=(q["signed_volume_mm3"]-vol)/vol if q["signed_volume_mm3"] is not None else None,
       touches_grid_boundary=any(bool(np.take(m,i,axis=k).any()) for k in range(3) for i in (0,-1)),
       method="Lewiner marching cubes at 0.5, one voxel zero padding; no smoothing or repair",
       review="PENDING",clinical_navigation_allowed=False)
    return p,f,q
