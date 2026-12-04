"""Bounded exact native-grid skeleton candidates and cross-network proximity."""
import numpy as np
from scipy.spatial import cKDTree
from atlas_territories import grid,sample_lobes,LOBES
MAX_TILE_VOXELS=8_000_000
MAX_NODES=100_000
MAX_EDGES=300_000
MAX_TILES=64
MAX_RELATIONS=100_000

def bounds(mask):
    if not mask.any():return None
    return [(int(x[0]),int(x[-1])+1) for k in range(3) for x in [np.flatnonzero(np.any(mask,axis=tuple(j for j in range(3) if j!=k)))]]

def tiles(box):
    pending=[box];result=[]
    while pending:
        b=pending.pop(0);shape=[hi-lo for lo,hi in b]
        if np.prod(np.maximum(shape,3))<=MAX_TILE_VOXELS:result.append(b);continue
        k=int(np.argmax(shape));lo,hi=b[k];mid=(lo+hi)//2
        if mid==lo or len(pending)+len(result)+2>MAX_TILES:raise ValueError("Native tiling budget")
        l=b.copy();r=b.copy();l[k]=(lo,mid);r[k]=(mid,hi);pending.extend([l,r])
    return sorted(result)

def network(mask,affine,labels=None,*,builder=None):
    if builder is None:
        from anatomical_branch_graph import build as builder
    a,s=grid(mask.shape,affine)
    if not np.all((mask==0)|(mask==1)):raise ValueError("Nonbinary network mask")
    whole=int(np.count_nonzero(mask));box=bounds(mask)
    result={"state":"EMPTY_MASK" if not whole else "REVIEW_PENDING","foreground_voxels":whole,
        "volume_ml":whole*abs(float(np.linalg.det(a[:3,:3])))/1000,"nodes_ijk":[],"nodes_ras_mm":[],
        "radii_mm":[],"degrees":[],"seam_nodes":[],"node_lobes":[],"edges":[],"branches":[],"tiles":[]}
    if box is None:return result
    for b in tiles(box):
        sl=tuple(slice(lo,hi) for lo,hi in b);m=np.asarray(mask[sl]);n=int(np.count_nonzero(m))
        row={"bounds_ijk":[list(x) for x in b],"voxels":n,"state":"EMPTY" if not n else "REVIEW_PENDING"}
        result["tiles"].append(row)
        if not n:continue
        a1=a.copy();a1[:3,3]=a[:3,:3]@np.array([lo for lo,_ in b])+a[:3,3]
        local=np.pad(m,[(0,max(0,3-v)) for v in m.shape])
        try:
            g=builder(local,a1);p=np.asarray(g["nodes_voxel_ijk"],dtype=int)
            if p.ndim!=2 or p.shape[1]!=3 or not len(p) or np.any(p<0) or np.any(p>=m.shape) or not np.all(m[tuple(p.T)]):raise ValueError("Skeleton outside source mask")
            off=len(result["nodes_ijk"])
            if off+len(p)>MAX_NODES or len(result["edges"])+len(g["edges"])>MAX_EDGES:raise ValueError("Network budget")
            native=p+np.array([lo for lo,_ in b]);xyz=native@a[:3,:3].T+a[:3,3]
            if not np.allclose(xyz,g["nodes_ras_mm"],rtol=0,atol=1e-4):raise ValueError("Graph coordinate mismatch")
            seam=np.zeros(len(p),dtype=bool)
            for k in range(3):
                # Exclude cut faces and acquisition-boundary endpoints, not
                # the outer tight bounding box unless it reaches source edge.
                if b[k][0]>box[k][0] or b[k][0]==0:seam|=p[:,k]<=1
                if b[k][1]<box[k][1] or b[k][1]==mask.shape[k]:seam|=p[:,k]>=m.shape[k]-2
            lv=sample_lobes(labels,native) if labels is not None else np.zeros(len(p),dtype=np.uint8)
            result["nodes_ijk"].extend(native.tolist());result["nodes_ras_mm"].extend(xyz.tolist())
            result["radii_mm"].extend(g["node_EDT_radius_mm"]);result["degrees"].extend(g["node_degree"])
            result["seam_nodes"].extend(seam.tolist());result["node_lobes"].extend(lv.tolist())
            result["edges"].extend([[i+off,j+off] for i,j in g["edges"]])
            for branch in g["branches"]:
                path=np.asarray(branch["voxel_node_ids"],dtype=int)
                count=np.bincount(lv[path],minlength=6)
                winner=int(np.argmax(count[1:])+1)
                fraction=float(count[winner]/len(path))
                result["branches"].append({"id":len(result["branches"]),"tile":len(result["tiles"])-1,
                    "nodes":(path+off).tolist(),"length_mm":branch["length_mm"],
                    "minimum_EDT_radius_mm":branch["minimum_EDT_radius_mm"],"mean_EDT_radius_mm":branch["mean_EDT_radius_mm"],
                    "closed":branch["closed"],"lobe_node_counts":count.tolist(),"dominant_lobe":LOBES[winner] if fraction>=.8 else None,
                    "dominant_fraction":fraction,"seam_contact":bool(seam[path].any())})
            row.update(nodes=len(p),edges=len(g["edges"]),cycle_rank=g["cycle_rank"],graph_components=len(g["graph_components"]),
                       mask_components=g["mask_components_6"],components_without_skeleton=g["mask_components_without_skeleton"])
        except (ValueError,RuntimeError,MemoryError):
            row["state"]="BLOCKED";row["reason"]="SKELETON_OR_BUDGET_REJECTED"
    occupied=[r for r in result["tiles"] if r["voxels"]]
    blocked=[r for r in occupied if r["state"]=="BLOCKED"]
    result["state"]="BLOCKED" if not result["nodes_ijk"] else "PARTIAL_OR_PARTITIONED" if blocked or len(result["tiles"])>1 or any(r.get("components_without_skeleton") for r in occupied) else "REVIEW_PENDING"
    result["skeletonized_input_voxels"]=sum(r["voxels"] for r in occupied if r["state"]=="REVIEW_PENDING")
    result["blocked_input_voxels"]=sum(r["voxels"] for r in blocked)
    result["graph_components"]=sum(r.get("graph_components",0) for r in occupied)
    result["cycle_rank"]=sum(r.get("cycle_rank",0) for r in occupied)
    result["total_branch_length_mm"]=sum(b["length_mm"] for b in result["branches"])
    result["tile_seams_connected"]=False
    return result

def proximity(networks,max_distance_mm=10.):
    """Nearest same-lobe *sample* associations, never graph connectivity."""
    a=networks.get("airway")
    relations=[];summary={}
    if not a or not a["nodes_ijk"]:return relations,summary
    ap=np.asarray(a["nodes_ras_mm"]);al=np.asarray(a["node_lobes"])
    for vessel in ("artery","vein"):
        v=networks.get(vessel)
        if not v or not v["nodes_ijk"]:continue
        vp=np.asarray(v["nodes_ras_mm"]);vl=np.asarray(v["node_lobes"]);n=0;eligible=0;truncated=False;ambiguous=0
        for lobe in range(1,6):
            ai=np.flatnonzero(al==lobe);vi=np.flatnonzero(vl==lobe);eligible+=len(ai)
            if not len(ai) or not len(vi):continue
            d,j=cKDTree(vp[vi]).query(ap[ai],k=2 if len(vi)>1 else 1,workers=1)
            if len(vi)>1:
                unclear=(d[:,1]-d[:,0])<=1e-6
                ambiguous+=int(np.count_nonzero(unclear & (d[:,0]<=max_distance_mm)))
                ai=ai[~unclear];j=j[~unclear,0];d=d[~unclear,0]
            for x,y,distance in zip(ai,vi[j],d):
                if distance>max_distance_mm:continue
                if len(relations)>=MAX_RELATIONS:truncated=True;break
                relations.append({"airway_node":int(x),"vascular_network":vessel,"vascular_node":int(y),"lobe":LOBES[lobe],"distance_mm":float(distance),"kind":"PROXIMITY_ONLY"})
                n+=1
        summary[vessel]={"same_lobe_airway_nodes":eligible,"matches":n,"equidistant_samples_unmatched":ambiguous,"max_distance_mm":max_distance_mm,"budget_truncated":truncated}
    return relations,summary
