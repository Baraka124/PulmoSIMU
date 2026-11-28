"""Boundary conditions for small conforming tetrahedral fluid domains."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from surface_topology import topology

def prepare(nodes,tets,boundary,patches):
    x=np.asarray(nodes,dtype=float);t=np.asarray(tets);f=np.asarray(boundary)
    if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all() or not 4<=len(x)<=20000 or t.ndim!=2 or t.shape[1]!=4 or not 1<=len(t)<=12000 or not np.issubdtype(t.dtype,np.integer) or np.any(t<0) or np.any(t>=len(x)):
        raise ValueError("Bounded tetrahedral domain required")
    if len(np.unique(t))!=len(x) or len(np.unique(np.sort(t,axis=1),axis=0))!=len(t):raise ValueError("Unused nodes or duplicate tetrahedra")
    v=x[t];det=np.linalg.det(v[:,1:]-v[:,:1])
    if np.any(det<=1e-12):raise ValueError("Nonpositive element orientation")
    if f.ndim!=2 or f.shape[1]!=3 or not np.issubdtype(f.dtype,np.integer) or np.any(f<0) or np.any(f>=len(x)):raise ValueError("Invalid boundary")
    all_faces=t[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3)
    keys,first,counts=np.unique(np.sort(all_faces,axis=1),axis=0,return_index=True,return_counts=True)
    if np.any(counts>2) or len(f)!=int(np.sum(counts==1)) or not np.array_equal(np.unique(np.sort(f,axis=1),axis=0),keys[counts==1]):
        raise ValueError("Boundary must equal the complete exterior")
    def parity(v):return ((v[:,0]>v[:,1]).astype(int)+(v[:,0]>v[:,2])+(v[:,1]>v[:,2]))%2
    order=np.lexsort(tuple(np.sort(f,axis=1)[:,k] for k in (2,1,0)))
    expected=all_faces[first[counts==1]]
    if not np.array_equal(parity(f[order]),parity(expected)):raise ValueError("Boundary orientation mismatch")
    audit=topology(x,f)
    if not audit["closed_oriented_edge_vertex_manifold"]:raise ValueError("Nonmanifold exterior")
    # Face-connected single fluid component.
    sorted_faces=np.sort(all_faces,axis=1);order=np.lexsort(tuple(sorted_faces[:,k] for k in (2,1,0)))
    starts=np.r_[0,np.flatnonzero(np.any(sorted_faces[order][1:]!=sorted_faces[order][:-1],axis=1))+1]
    pairs=starts[counts==2]
    a,b=order[pairs]//4,order[pairs+1]//4
    if connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(len(t),len(t))).tocsr(),directed=False,return_labels=False)!=1:
        raise ValueError("Single face-connected fluid domain required")
    if not isinstance(patches,list) or not 2<=len(patches)<=32:raise ValueError("Explicit inlet and outlet patches required")
    tags=np.zeros(len(f),dtype=np.int32);names=set();roles=set();rows=[]
    tri=x[f];area_vector=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])/2
    for k,patch in enumerate(patches,1):
        if not isinstance(patch,dict) or set(patch)!={"name","role","face_ids","pressure_Pa"}:raise ValueError("Explicit patch specification required")
        name=patch["name"];role=patch["role"];ids=patch["face_ids"];p=patch["pressure_Pa"]
        if not isinstance(name,str) or not name or len(name)>64 or name in names or role not in ("inlet","outlet") or type(p) not in (int,float) or not np.isfinite(p) or abs(p)>1e6:
            raise ValueError("Invalid pressure patch")
        if not isinstance(ids,list) or not ids or any(type(i) is not int or not 0<=i<len(f) for i in ids) or len(set(ids))!=len(ids) or np.any(tags[ids]):
            raise ValueError("Duplicate or overlapping patch faces")
        tags[ids]=k;names.add(name);roles.add(role)
        rows.append({"tag":k,"name":name,"role":role,"pressure_Pa":float(p),"face_count":len(ids),
            "area_mm2":float(np.linalg.norm(area_vector[ids],axis=1).sum())})
    if roles!={"inlet","outlet"} or not np.any(tags==0):raise ValueError("Inlet, outlet and no-slip wall required")
    wall=np.unique(f[tags==0])
    for r in rows:
        patch_nodes=np.unique(f[tags==r["tag"]])
        if not np.setdiff1d(patch_nodes,wall).size:raise ValueError("Pressure patch has no free velocity vertex; refine mesh")
    return tags,wall,rows
