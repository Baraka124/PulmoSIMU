"""INT06C: conservative voxel-union passage bounds, not clinical or shaft clearance."""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage
from segmentation_pipeline import sha

def assess(data,affine,graph,bounds,spatial):
    a=np.asarray(affine,float);spacing=np.linalg.norm(a[:3,:3],axis=0)
    if not np.all(np.isfinite(spacing)) or np.any(spacing<=0) or not np.allclose((a[:3,:3]/spacing).T@(a[:3,:3]/spacing),np.eye(3),atol=1e-5,rtol=0):
        raise ValueError("Orthogonal physical grid required")
    if spatial["all_nodes_inside_mask"] is not True or spatial["all_surface_vertices_match"] is not True:
        raise ValueError("Source spatial discrepancies")
    if len(bounds)!=3 or any(len(b)!=2 or not 0<=b[0]<b[1]<=data.shape[i] for i,b in enumerate(bounds)):
        raise ValueError("Invalid source crop")
    crop=np.asarray(data[tuple(slice(lo,hi) for lo,hi in bounds)])
    if crop.size>8000000 or not np.all((crop==0)|(crop==1)):
        raise ValueError("Invalid crop budget")
    p=np.asarray(graph["nodes_voxel_ijk"]);ras=np.asarray(graph["nodes_ras_mm"],float)
    if p.ndim!=2 or p.shape[1]!=3 or not 0<len(p)<=100000 or not np.issubdtype(p.dtype,np.integer) or np.any(p<0) or np.any(p>=crop.shape) or not np.all(crop[tuple(p.T)]==1):
        raise ValueError("Invalid mask nodes")
    origin=np.array([lo for lo,_ in bounds])
    if ras.shape!=p.shape or not np.allclose(ras,(p+origin)@a[:3,:3].T+a[:3,3],atol=1e-4,rtol=0):
        raise ValueError("Source coordinate mismatch")
    edt=ndimage.distance_transform_edt(np.pad(crop,1),sampling=spacing)[tuple((p+1).T)]
    if not np.allclose(edt,graph["node_EDT_radius_mm"],atol=1e-5,rtol=1e-7):
        raise ValueError("Recomputed EDT disagrees")
    # Distance to a background voxel box is at least center distance minus half its diagonal.
    # Treat crop exterior as background too. This is conservative for the voxel union only.
    diagonal=float(np.linalg.norm(spacing)/2)
    node=np.maximum(0,edt-diagonal)
    e=np.asarray(graph["edges"],dtype=np.int64).reshape(-1,2)
    if len(e)>300000 or np.any(e<0) or np.any(e>=len(p)) or np.any(e[:,0]>=e[:,1]) or np.any(np.abs(p[e[:,0]]-p[e[:,1]])>1):
        raise ValueError("Invalid graph edges")
    length=np.linalg.norm(ras[e[:,0]]-ras[e[:,1]],axis=1)
    x,y=node[e[:,0]],node[e[:,1]]
    # Distance to complement is 1-Lipschitz. Min of max of the two endpoint cones.
    lower=np.maximum.reduce([np.zeros(len(e)),(x+y-length)/2,x-length,y-length])
    bad=np.asarray(spatial["unsupported_edge_indices"],dtype=np.int64)
    if np.any(bad<0) or np.any(bad>=len(e)):
        raise ValueError("Invalid unsupported edges")
    lower[bad]=0
    return {"node_count":len(p),"edge_count":len(e),"spacing_mm":spacing.tolist(),"half_voxel_diagonal_mm":diagonal,
            "node_lower_bound_mm":node.tolist(),"edge_lower_bound_mm":lower.tolist(),
            "model":"UNION_OF_FOREGROUND_VOXEL_BOXES_WITH_ZERO_PADDED_CROP","continuous_voxel_union_ball_bound":True,
            "actual_lumen_clearance_verified":False,"shaft_clearance_verified":False,"clinical_navigation_allowed":False}

def run(out,data,affine,geometry,spatial):
    out=Path(out);g=out/"branches/branch-graph.json";s=out/"branches/spatial-evidence.json"
    if spatial["graph_sha256"]!=sha(g) or spatial["source_sha256"]!=geometry["ct_sha256"] or spatial["mask_raw_sha256"]!=sha(out/"airway-mask/mask.raw"):
        raise ValueError("Spatial evidence identity mismatch")
    result=assess(data,affine,json.loads(g.read_text()),geometry["branch_crop_bounds_ijk"],spatial)
    result.update(schema="pulmo.airway-passage-bounds/1",review="PENDING",graph_sha256=sha(g),spatial_sha256=sha(s),source_sha256=geometry["ct_sha256"],mask_raw_sha256=spatial["mask_raw_sha256"])
    (out/"branches/passage-bounds.json").write_text(json.dumps(result,allow_nan=False,separators=(",",":")))
    return result
