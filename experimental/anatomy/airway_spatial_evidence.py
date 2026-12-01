"""INT06B: independently sample actual source mask, GLB vertices and skeleton.
No clinical clearance, airway labels, inferred gap repair or procedural approval.
"""
import json
import struct
from pathlib import Path
import numpy as np
from scipy import ndimage
from segmentation_pipeline import sha

def require(condition,message):
    if not condition: raise ValueError(message)

def vertices(path):
    # Strictly parse the single primitive produced by anatomy_fidelity.make_glb.
    raw=Path(path).read_bytes()
    require(28<=len(raw)<=128*1024**2,"GLB budget")
    magic,version,total=struct.unpack_from("<4sII",raw)
    require(magic==b"glTF" and version==2 and total==len(raw),"GLB header")
    size,kind=struct.unpack_from("<I4s",raw,12)
    require(kind==b"JSON" and 0<size<=1048576 and 28+size<=len(raw),"GLB JSON")
    doc=json.loads(raw[20:20+size])
    length,kind=struct.unpack_from("<I4s",raw,20+size)
    require(kind==b"BIN\x00" and 28+size+length==len(raw),"GLB binary")
    require(doc["scene"]==0 and doc["scenes"]==[{"nodes":[0]}] and len(doc["nodes"])==1 and doc["nodes"][0].get("mesh")==0 and not set(doc["nodes"][0])&{"matrix","translation","rotation","scale","children"},"Unexpected GLB transform")
    require(len(doc["meshes"])==1 and len(doc["meshes"][0]["primitives"])==1,"Unexpected mesh")
    acc=doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    view=doc["bufferViews"][acc["bufferView"]]
    n=acc["count"];offset=view.get("byteOffset",0)+acc.get("byteOffset",0)
    require(acc["componentType"]==5126 and acc["type"]=="VEC3" and "sparse" not in acc and view["buffer"]==0 and view.get("byteStride",12)==12 and type(n) is int and 0<n<=1500000 and offset>=0 and offset+12*n<=length and acc.get("byteOffset",0)+12*n<=view["byteLength"],"Invalid position accessor")
    p=np.frombuffer(raw,dtype="<f4",count=3*n,offset=28+size+offset).reshape(n,3)
    require(np.isfinite(p).all(),"Nonfinite mesh vertices")
    return p

def sample(mask,points):
    # Padded zero boundary matches the original marching-cubes producer.
    return ndimage.map_coordinates(mask,points.T,order=1,mode="grid-constant",cval=0.,prefilter=False,output=np.float64)

def assess(data,affine,graph,bounds,model,mesh):
    data=np.asarray(data);a=np.asarray(affine,float);m=np.asarray(model,float)
    require(data.ndim==3 and a.shape==(4,4) and m.shape==(4,4) and np.isfinite(a).all() and np.isfinite(m).all(),"Invalid source frame")
    require(len(bounds)==3 and all(len(b)==2 and 0<=b[0]<b[1]<=data.shape[i] for i,b in enumerate(bounds)),"Invalid crop")
    origin=np.array([b[0] for b in bounds]);shape=tuple(b[1]-b[0] for b in bounds)
    p=np.asarray(graph["nodes_voxel_ijk"]);ras=np.asarray(graph["nodes_ras_mm"],float)
    require(p.ndim==2 and p.shape[1]==3 and 0<len(p)<=100000 and np.issubdtype(p.dtype,np.integer) and np.all(p>=0) and np.all(p<shape) and ras.shape==p.shape and np.isfinite(ras).all(),"Invalid graph coordinates")
    q=p+origin;expected=q@a[:3,:3].T+a[:3,3]
    crop_frame=a.copy();crop_frame[:3,3]+=a[:3,:3]@origin
    require(list(shape)==graph["shape"] and np.allclose(graph["voxel_to_ras_mm"],crop_frame,atol=1e-4,rtol=0) and np.allclose(expected,ras,atol=1e-4,rtol=0),"Crop/source frame mismatch")
    occupied=data[tuple(q.T)]==1
    e=np.asarray(graph["edges"],dtype=np.int64).reshape(-1,2)
    require(len(e)<=300000 and np.all(e>=0) and np.all(e<len(p)) and np.all(e[:,0]<e[:,1]) and np.all(np.abs(q[e[:,0]]-q[e[:,1]])<=1),"Invalid skeleton edges")
    # Sample each voxel-neighbour segment at eighths, including its endpoints.
    # This is a finite occupancy probe, not a continuous clearance certificate.
    bad=[];minimum=1.
    for start in range(0,len(e),8192):
        chunk=e[start:start+8192];x=q[chunk[:,0]];y=q[chunk[:,1]]
        xyz=x[:,None,:]+(y-x)[:,None,:]*np.linspace(0,1,9)[None,:,None]
        values=sample(data,xyz.reshape(-1,3)).reshape(-1,9)
        minimum=min(minimum,float(values.min()))
        bad.extend((start+np.flatnonzero(values.min(axis=1)<.5-1e-8)).tolist())
    # Check every actual GLB vertex against the original trilinear 0.5 isosurface.
    inv=np.linalg.inv(m@a);max_error=0.;surface_fail=0
    for start in range(0,len(mesh),65536):
        xyz=mesh[start:start+65536].astype(float)@inv[:3,:3].T+inv[:3,3]
        err=np.abs(sample(data,xyz)-.5)
        max_error=max(max_error,float(err.max()));surface_fail+=int(np.count_nonzero(err>1e-3))
    deg=np.bincount(e.ravel(),minlength=len(p));junctions=int(np.count_nonzero(deg>=3))
    return {"node_count":len(p),"nodes_inside_mask":int(occupied.sum()),"edge_count":len(e),"edge_samples_per_edge":9,"edges_below_isovalue":len(bad),"edge_minimum_sample":minimum if len(e) else None,"unsupported_edge_indices":bad,"junction_voxel_candidates":junctions,"surface_vertex_count":len(mesh),"surface_vertices_outside_tolerance":surface_fail,"surface_max_isovalue_error":max_error,"surface_isovalue_tolerance":.001,"all_nodes_inside_mask":bool(occupied.all()),"all_sampled_edges_supported":not bad,"all_surface_vertices_match":surface_fail==0,"continuous_clearance_verified":False,"clinical_navigation_allowed":False}

def run(out,data,affine,geometry):
    out=Path(out);graphpath=out/"branches/branch-graph.json";mp=out/"airway-surface/reconstruction.json";glb=out/"airway-surface/airway.glb";raw=out/"airway-mask/mask.raw"
    graph=json.loads(graphpath.read_text());meta=json.loads(mp.read_text())
    require(meta["source_sha256"]==geometry["ct_sha256"] and meta["mask_sha256"]==sha(raw) and meta["mesh_sha256"]==sha(glb) and graph["ct_sha256"]==geometry["branch_crop_ct_sha256"] and graph["mask_sha256"]==geometry["branch_crop_mask_sha256"],"Source identity mismatch")
    require(np.allclose(meta["sform_RAS_mm"],affine,atol=1e-4,rtol=0) and list(data.shape)==meta["source_shape_vox"],"Source frame mismatch")
    mask=np.memmap(raw,dtype=np.uint8,mode="r",shape=data.shape,order="F")
    require(np.array_equal(mask,data),"Original and surface mask differ")
    r=assess(mask,affine,graph,geometry["branch_crop_bounds_ijk"],meta["model_from_ras_mm"],vertices(glb))
    r.update(schema="pulmo.airway-spatial-evidence/1",source_sha256=meta["source_sha256"],mask_raw_sha256=meta["mask_sha256"],mesh_sha256=meta["mesh_sha256"],graph_sha256=sha(graphpath),reconstruction_sha256=sha(mp),review="PENDING",method="Original binary mask, 9-point trilinear edge probes and actual GLB vertex isovalue check",clinical_navigation_allowed=False)
    (out/"branches/spatial-evidence.json").write_text(json.dumps(r,allow_nan=False,separators=(",",":")))
    return r
