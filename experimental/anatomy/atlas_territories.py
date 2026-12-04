"""Native-grid lobar geometry and explicitly estimated terminal territories."""
import itertools
import numpy as np
from scipy.spatial import cKDTree
LOBES={1:"LUL",2:"LLL",3:"RUL",4:"RML",5:"RLL"}
PAIRS=list(itertools.combinations(LOBES,2))
MAX_VOXELS=60_000_000
MAX_SEEDS=4096
MAX_DISTANCE_MM=80.
MIN_MARGIN_MM=2.

def grid(shape,a):
    if len(shape)!=3 or min(shape)<2 or np.prod(shape)>MAX_VOXELS:raise ValueError("Atlas native grid budget")
    a=np.asarray(a,dtype=float)
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]):raise ValueError("Invalid atlas frame")
    s=np.linalg.norm(a[:3,:3],axis=0)
    if np.any(s<.1) or np.any(s>10) or not np.allclose((a[:3,:3]/s).T@(a[:3,:3]/s),np.eye(3),atol=1e-5,rtol=0):raise ValueError("Orthogonal mm grid required")
    return a,s

def validate_labels(lab):
    if lab.dtype!=np.uint8 or not np.all(lab<=5):raise ValueError("Expected 0..5 native lobar labels")

def lobe_geometry(labels,affine):
    a,s=grid(labels.shape,affine);validate_labels(labels)
    ml=abs(float(np.linalg.det(a[:3,:3])))/1000
    counts=np.bincount(labels.ravel(),minlength=6)
    rows={}
    for i,name in LOBES.items():
        m=labels==i;n=int(counts[i]);bounds=[];center=[];touch=[]
        if n:
            for k in range(3):
                sums=m.sum(axis=tuple(x for x in range(3) if x!=k),dtype=np.int64)
                occupied=np.flatnonzero(sums);lo,hi=int(occupied[0]),int(occupied[-1])+1
                bounds.append([lo,hi]);center.append(float(np.dot(sums,np.arange(len(sums),dtype=float))/n))
                if lo==0:touch.append(f"{k}:min")
                if hi==labels.shape[k]:touch.append(f"{k}:max")
        rows[name]={"voxels":n,"volume_ml":n*ml,"bounds_ijk":bounds or None,
                    "centroid_ras_mm":(a[:3,:3]@center+a[:3,3]).tolist() if center else None,
                    "boundary_faces":touch}
    # Each bit marks a voxel touching another lobe along a common native face.
    # A voxel can touch more than one pair. Count faces once, not marked voxels.
    contact=np.zeros(labels.shape,dtype=np.uint16)
    faces=np.zeros((len(PAIRS),3),dtype=np.int64)
    for axis in range(3):
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(0,-1);right[axis]=slice(1,None)
        left,right=tuple(left),tuple(right)
        l,r=labels[left],labels[right]
        for j,(u,v) in enumerate(PAIRS):
            m=((l==u)&(r==v))|((l==v)&(r==u))
            faces[j,axis]=np.count_nonzero(m)
            if faces[j,axis]:
                contact[left][m]|=np.uint16(1<<j);contact[right][m]|=np.uint16(1<<j)
    pair_rows=[]
    for j,(u,v) in enumerate(PAIRS):
        pair_rows.append({"lobes":[LOBES[u],LOBES[v]],"bit":1<<j,"face_counts":faces[j].tolist(),
             "area_mm2":float(np.dot(faces[j],np.prod(s)/s)),"cross_bilateral":bool((u<=2)!=(v<=2))})
    return contact,{"lobes":rows,"interfaces":pair_rows,"voxel_volume_ml":ml,"interface_definition":"Shared native voxel faces, not a directly observed fissure",
                    "cross_bilateral_contacts":sum(row["area_mm2"]>0 and row["cross_bilateral"] for row in pair_rows)}

def sample_lobes(labels,points):
    p=np.asarray(points,dtype=int)
    if not len(p):return np.empty(0,dtype=np.uint8)
    if p.ndim!=2 or p.shape[1]!=3 or np.any(p<0) or np.any(p>=np.array(labels.shape)):raise ValueError("Network point outside native grid")
    return labels[tuple(p.T)]

def territories(labels,affine,airway):
    """Lobe-constrained Euclidean nearest unrooted degree-one network point.

    No anatomic segment naming, physiological ventilation or extrapolation across lobes.
    A tile-boundary terminal is excluded. Ambiguous/out-of-radius voxels are unassigned.
    """
    a,s=grid(labels.shape,affine);validate_labels(labels)
    voxel_ml=abs(float(np.linalg.det(a[:3,:3])))/1000
    out=np.zeros(labels.shape,dtype=np.uint16)
    if not airway or not len(airway["nodes_ijk"]):
        return out,{"state":"NO_AIRWAY_GRAPH","seeds":[],"lobes":{},"assigned_voxels":0,"unassigned_voxels":int(np.count_nonzero(labels))}
    p=np.asarray(airway["nodes_ijk"],dtype=int);xyz=p@a[:3,:3].T+a[:3,3]
    values=sample_lobes(labels,p)
    degrees=np.asarray(airway["degrees"]);seam=np.asarray(airway["seam_nodes"],dtype=bool)
    if degrees.shape!=(len(p),) or seam.shape!=(len(p),):raise ValueError("Invalid airway nodes")
    terminal=np.flatnonzero((degrees==1)&~seam&(values>0))
    if len(terminal)>MAX_SEEDS:
        return out,{"state":"SEED_BUDGET","seeds":[],"lobes":{},"assigned_voxels":0,"unassigned_voxels":int(np.count_nonzero(labels))}
    seeds=[{"id":j+1,"airway_node_id":int(i),"lobe":LOBES[int(values[i])],"ijk":p[i].tolist(),"ras_mm":xyz[i].tolist()} for j,i in enumerate(terminal)]
    rows={};assigned=0;total=int(np.count_nonzero(labels))
    for label,name in LOBES.items():
        indices=np.flatnonzero(values[terminal]==label);n=int(np.count_nonzero(labels==label));count=ambiguous=far=0
        maxdist=0.;distance_sum=0.
        if len(indices):
            tree=cKDTree(xyz[terminal[indices]])
            for k in range(labels.shape[2]):
                ij=np.argwhere(labels[:,:,k]==label)
                if not len(ij):continue
                points=np.column_stack((ij,np.full(len(ij),k)))
                loc=points@a[:3,:3].T+a[:3,3]
                d,i=tree.query(loc,k=2 if len(indices)>1 else 1,workers=1)
                if len(indices)>1:
                    nearest=d[:,0];chosen=i[:,0];unclear=(d[:,1]-nearest)<=MIN_MARGIN_MM
                else:nearest=d;chosen=i;unclear=np.zeros(len(ij),dtype=bool)
                distant=nearest>MAX_DISTANCE_MM
                good=~(unclear|distant)
                ambiguous+=int(np.count_nonzero(unclear&~distant));far+=int(np.count_nonzero(distant))
                if good.any():
                    v=ij[good];out[v[:,0],v[:,1],k]=indices[chosen[good]]+1
                    count+=int(good.sum());maxdist=max(maxdist,float(nearest[good].max()));distance_sum+=float(nearest[good].sum())
        assigned+=count
        rows[name]={"seed_count":len(indices),"lobe_voxels":n,"assigned_voxels":count,"ambiguous_voxels":ambiguous,"beyond_distance_voxels":far,
                    "unassigned_voxels":n-count,"assigned_volume_ml":count*voxel_ml,"unassigned_volume_ml":(n-count)*voxel_ml,"max_assigned_distance_mm":maxdist if count else None,"mean_assigned_distance_mm":distance_sum/count if count else None}
    return out,{"state":"ESTIMATED_REVIEW_PENDING" if assigned else "NO_SUPPORTED_ASSIGNMENTS","seeds":seeds,"lobes":rows,
                "assigned_voxels":assigned,"unassigned_voxels":total-assigned,"max_distance_mm":MAX_DISTANCE_MM,"ambiguity_margin_mm":MIN_MARGIN_MM,
                "method":"Within-lobe Euclidean nearest unrooted terminal sample; excluded tile-seam points; unresolved values are 0"}
