"""Conforming Freudenthal tetrahedralisation of occupied voxel cells.
Exact voxel-cell union, not boundary-fitted or adaptive anatomical meshing.
"""
import itertools
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from surface_topology import topology

MAX_FOREGROUND=50_000
MAX_GRID=2_000_000

def build(mask,affine):
    m=np.asarray(mask);a=np.asarray(affine,dtype=float)
    if m.ndim!=3 or min(m.shape)<3 or m.size>MAX_GRID or not np.all((m==0)|(m==1)):
        raise ValueError("Bounded binary mask required")
    n=int(np.count_nonzero(m))
    if not 1<=n<=MAX_FOREGROUND:raise ValueError("Foreground exceeds reference tetrahedral budget or is empty")
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]):
        raise ValueError("Invalid affine")
    s=np.linalg.norm(a[:3,:3],axis=0)
    if np.any(s<.1) or np.any(s>10) or not np.allclose((a[:3,:3]/s).T@(a[:3,:3]/s),np.eye(3),rtol=0,atol=1e-5):
        raise ValueError("Orthogonal mm grid required")
    cells=np.argwhere(m)
    offsets=np.array(list(itertools.product((0,1),repeat=3)),dtype=np.int64)
    lookup={tuple(p):i for i,p in enumerate(offsets)}
    # One consistent diagonal per lattice face, including neighboring cells.
    patterns=[]
    for perm in itertools.permutations(range(3)):
        q=np.zeros(3,dtype=int);row=[lookup[tuple(q)]]
        for axis in perm:
            q[axis]=1;row.append(lookup[tuple(q)])
        patterns.append(row)
    corners,ids=np.unique((cells[:,None,:]+offsets).reshape(-1,3),axis=0,return_inverse=True)
    ids=ids.reshape(n,8)
    nodes=(corners-.5)@a[:3,:3].T+a[:3,3]
    tets=ids[:,np.asarray(patterns)].reshape(-1,4).astype(np.int32)
    def det(t):
        v=nodes[t];return np.linalg.det(v[:,1:]-v[:,:1])
    d=det(tets);neg=d<0
    tets[neg]=tets[neg][:,[0,2,1,3]]
    d=det(tets)
    if np.any(d<=1e-12):raise ValueError("Degenerate or inverted tetrahedron")
    volume=d/6
    expected=n*abs(float(np.linalg.det(a[:3,:3])))
    if not np.isclose(volume.sum(),expected,rtol=1e-9,atol=1e-8):
        raise ValueError("Volume conservation failed")
    v=nodes[tets]
    edge2=sum(np.sum((v[:,i]-v[:,j])**2,axis=1) for i,j in itertools.combinations(range(4),2))
    ratio=12*(3*volume)**(2/3)/edge2
    # Positive tetrahedron orientation induces outward boundary face winding.
    faces=tets[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3)
    keys=np.sort(faces,axis=1)
    order=np.lexsort((keys[:,2],keys[:,1],keys[:,0]))
    keys=keys[order]
    starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1]
    count=np.diff(np.r_[starts,len(order)])
    if np.any(count>2):raise ValueError("Nonconforming tetrahedral face incidence")
    pair=starts[count==2];left=order[pair];right=order[pair+1]
    def parity(f):
        return ((f[:,0]>f[:,1]).astype(int)+(f[:,0]>f[:,2])+(f[:,1]>f[:,2]))%2
    if np.any(parity(faces[left])==parity(faces[right])):raise ValueError("Internal face orientation mismatch")
    matrix=coo_matrix((np.ones(len(left),dtype=np.uint8),(left//4,right//4)),shape=(len(tets),len(tets))).tocsr()
    nc,_=connected_components(matrix,directed=False)
    mask_nc=int(ndi.label(m,structure=ndi.generate_binary_structure(3,1))[1])
    if nc!=mask_nc:raise ValueError("Tetrahedral face connectivity differs from voxel face connectivity")
    boundary=faces[order[starts[count==1]]]
    bq=topology(nodes,boundary)
    # Edge or vertex-only contacts are reported, not welded into a valid PDE domain.
    boundary_ok=bq["closed_oriented_edge_vertex_manifold"]
    report={"schema":"pulmo.voxel-tetrahedral-domain/1","nodes":len(nodes),"tetrahedra":len(tets),
       "foreground_voxels":n,"internal_faces":int(np.count_nonzero(count==2)),"boundary_faces":len(boundary),
       "volume_mm3":float(volume.sum()),"expected_voxel_volume_mm3":expected,
       "relative_volume_error":float((volume.sum()-expected)/expected),
       "element_volume_min_mm3":float(volume.min()),"mean_ratio_min":float(ratio.min()),
       "mean_ratio_p05":float(np.percentile(ratio,5)),"mean_ratio_max":float(ratio.max()),
       "positive_element_orientation":True,"face_connected_components":int(nc),
       "boundary_topology":bq,"candidate_domain_topology_ok":boundary_ok,
       "method":"six Freudenthal tetrahedra per occupied voxel cell, global shared corner nodes",
       "units":"RAS mm","limitations":["Voxel staircase boundary, no adaptive or surface-fitted refinement",
           "No inlet/outlet boundary conditions","Positive mesh elements do not certify solver convergence or anatomy"],
       "review":"PENDING","clinical_navigation_allowed":False}
    return nodes,tets,boundary,ratio.astype(np.float32),report
