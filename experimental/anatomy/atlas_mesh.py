"""Exact source-mask surfaces with shared RAS metric frame and audited STL candidates."""
import json
import struct
import numpy as np
from atlas_networks import bounds
from atlas_territories import grid
MAX_FACES=600_000
MAX_TOTAL_FACES=1_800_000
COLORS={"LUL":[.22,.57,.85,1],"LLL":[.23,.76,.78,1],"RUL":[.89,.67,.24,1],"RML":[.89,.43,.32,1],"RLL":[.60,.43,.79,1],
        "airway":[.80,.84,.86,1],"artery":[.24,.43,.91,1],"vein":[.91,.30,.30,1]}

def frame(shape,affine):
    a,_=grid(shape,affine);center=a[:3,:3]@((np.asarray(shape)-1)/2)+a[:3,3]
    r=np.array([[1,0,0],[0,0,1],[0,-1,0]],dtype=float)
    t=np.eye(4);t[:3,:3]=r/1000;t[:3,3]=-r@center/1000
    return t

def surface(mask,affine):
    from skimage.measure import marching_cubes
    from surface_topology import topology
    a,_=grid(mask.shape,affine);box=bounds(mask)
    if not box:raise ValueError("Empty source mask")
    sl=tuple(slice(lo,hi) for lo,hi in box)
    p,f,_,_=marching_cubes(np.pad(mask[sl].astype(np.uint8),1),.5,allow_degenerate=False,method="lewiner")
    if not 0<len(f)<=MAX_FACES:raise ValueError("Surface face budget")
    p=(p+np.array([lo-1 for lo,_ in box]))@a[:3,:3].T+a[:3,3]
    f=f.astype(np.int32)
    tri=p[f]-p.mean(axis=0)
    vol=float(np.einsum("ij,ij->i",tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6)
    if vol<0:f=f[:,[0,2,1]]
    q=topology(p,f);count=int(np.count_nonzero(mask))
    volume=count*abs(float(np.linalg.det(a[:3,:3])))
    q.update(mask_volume_mm3=volume,mesh_minus_mask_volume_fraction=(q["signed_volume_mm3"]-volume)/volume if q["signed_volume_mm3"] is not None else None,
             source_boundary_contact=any(lo==0 or hi==mask.shape[k] for k,(lo,hi) in enumerate(box)),method="Native Lewiner 0.5; zero padding; no smoothing or repair",
             review="PENDING",self_intersections_assessed=False,print_certified=False)
    return p,f,q

def stl(path,p,f):
    tri=p[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    norm=cross/np.linalg.norm(cross,axis=1)[:,None]
    dtype=np.dtype([("normal","<f4",(3,)),("vertices","<f4",(3,3)),("attr","<u2")])
    rows=np.zeros(len(f),dtype=dtype);rows["normal"]=norm;rows["vertices"]=tri
    with path.open("wb") as out:
        out.write(b"PulmoSIMU research surface; RAS millimetres; not print certified".ljust(80,b"\0"))
        out.write(struct.pack("<I",len(f)));out.write(rows.tobytes())

def glb(layers,transform):
    """Multi-mesh GLB. Named structures, no transforms between layers."""
    doc={"asset":{"version":"2.0","generator":"PulmoSIMU R4 atlas"},"scene":0,"scenes":[{"nodes":[]}],
        "nodes":[],"meshes":[],"materials":[],"buffers":[],"bufferViews":[],"accessors":[]}
    blocks=[];offset=0
    def accessor(arr,typ,ctype,target,extrema=False):
        nonlocal offset
        raw=arr.tobytes();padding=b"\0"*((-len(raw))%4);idx=len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer":0,"byteOffset":offset,"byteLength":len(raw),"target":target})
        blocks.append(raw+padding);offset+=len(raw)+len(padding)
        acc={"bufferView":idx,"componentType":ctype,"count":len(arr),"type":typ}
        if extrema:acc.update(min=arr.min(axis=0).tolist(),max=arr.max(axis=0).tolist())
        doc["accessors"].append(acc);return len(doc["accessors"])-1
    for name,p,f in layers:
        p=(p@transform[:3,:3].T+transform[:3,3]).astype("<f4");f=f.astype("<u4")
        tri=p[f].astype(float);cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm=np.zeros(p.shape,dtype=float)
        for i in range(3):np.add.at(norm,f[:,i],cross)
        ln=np.linalg.norm(norm,axis=1)
        if np.any(ln<=1e-15):raise ValueError("Undefined vertex normal")
        norm=(norm/ln[:,None]).astype("<f4")
        pi=accessor(p,"VEC3",5126,34962,True);ni=accessor(norm,"VEC3",5126,34962);fi=accessor(f.ravel(),"SCALAR",5125,34963)
        index=len(doc["nodes"]);doc["nodes"].append({"mesh":index,"name":name});doc["scenes"][0]["nodes"].append(index)
        doc["materials"].append({"name":name,"pbrMetallicRoughness":{"baseColorFactor":COLORS[name],"metallicFactor":0,"roughnessFactor":.9},"doubleSided":True})
        doc["meshes"].append({"name":name,"primitives":[{"attributes":{"POSITION":pi,"NORMAL":ni},"indices":fi,"material":index}]})
    doc["buffers"]=[{"byteLength":offset}]
    raw=json.dumps(doc,separators=(",",":"),allow_nan=False).encode();raw+=b" "*((-len(raw))%4)
    return struct.pack("<4sII",b"glTF",2,12+8+len(raw)+8+offset)+struct.pack("<I4s",len(raw),b"JSON")+raw+struct.pack("<I4s",offset,b"BIN\0")+b"".join(blocks)

def export(output,shape,affine,masks,*,display_refinement=False):
    masks=list(masks)
    output.mkdir();transform=frame(shape,affine);layers=[];display_layers=[];report={};faces=0;display_faces=0
    for name,mask in masks:
        from r5_integrity import mask_diagnostics
        source=mask_diagnostics(mask)
        try:
            p,f,q=surface(mask,affine)
            if faces+len(f)>MAX_TOTAL_FACES:raise ValueError("Atlas face budget")
            q.update(source);q["state"]="SURFACE_REVIEW_PENDING";q["stl"]=None
            if q["closed_oriented_edge_vertex_manifold"] and q["signed_volume_mm3"]>0:
                # No certified print readiness: possible self intersections and
                # acquisition-edge caps are deliberately recorded, never repaired.
                path=output/(name+".stl");stl(path,p,f);q["stl"]=path.name
            layers.append((name,p,f));faces+=len(f);report[name]=q
            if display_refinement:
                from r5_surface_fidelity import refine
                try:
                    candidate,display_f,audit=p,f,{}
                    # Only lobar layers use resampling: independently reconstructed thin
                    # airway and vascular branches must not be erased by interpolation.
                    from r6_boundary import interface_pins, LOBES
                    ijk=(p-np.asarray(affine)[:3,3])@np.linalg.inv(np.asarray(affine)[:3,:3]).T
                    boundary=np.any((ijk<=-.49)|(ijk>=np.asarray(shape)-.51),axis=1)
                    interfaces=interface_pins(p,affine,[m for n,m in masks if n in LOBES and n!=name]) if name in LOBES else np.zeros(len(p),bool)
                    pinned=boundary|interfaces
                    if name in LOBES and not pinned.any():
                        from r5_volume_surface import candidate as volume_candidate
                        try:
                            candidate,display_f,audit=volume_candidate(mask,affine,p,f,q)
                        except (ValueError,RuntimeError,MemoryError):
                            audit={"state":"NATIVE_FALLBACK","reason":"VOLUME_EXTRACTION_OR_BUDGET"}
                    if audit.get("state")!="DISPLAY_CANDIDATE":
                        volume_audit=audit
                        candidate,audit=refine(p,f,np.linalg.norm(np.asarray(affine)[:3,:3],axis=0),thin_structure=name in ("airway","artery","vein"),pinned=pinned,vascular=name in ("artery","vein"),feature_guard=name in LOBES)
                        display_f=f
                        if volume_audit:audit["volume_attempt"]=volume_audit
                    audit.update(interface_pinned_vertices=int(interfaces.sum()),acquisition_pinned_vertices=int(boundary.sum()))
                except (ValueError,RuntimeError,MemoryError):
                    candidate=p;display_f=f; audit={"state":"NATIVE_FALLBACK","reason":"REFINEMENT_ERROR"}
                def area(x,tri):
                    total=0.
                    for start in range(0,len(tri),50000):
                        t=x[tri[start:start+50000]]
                        total+=float(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1).sum()/2)
                    return total
                reference_area=q["surface_area_mm2"]
                audit.update(native_surface_area_mm2=reference_area,display_surface_area_mm2=area(candidate,display_f),
                             native_faces=len(f),display_faces=len(display_f),scientific_geometry_replaced=False)
                q["display_refinement"]=audit
                if display_faces+len(display_f)>MAX_TOTAL_FACES:
                    candidate,display_f=p,f
                    q["display_refinement"]={"state":"NATIVE_FALLBACK","reason":"TOTAL_DISPLAY_FACE_BUDGET","interface_pinned_vertices":int(audit.get("interface_pinned_vertices",0)),"acquisition_pinned_vertices":int(audit.get("acquisition_pinned_vertices",0))}
                display_layers.append((name,candidate,display_f));display_faces+=len(display_f)
        except (ValueError,RuntimeError,MemoryError) as exc:
            reason=("SOURCE_LABEL_ABSENT" if not source["source_voxels"] else
                    "NATIVE_FACE_BUDGET" if isinstance(exc,ValueError) and str(exc) in ("Surface face budget","Atlas face budget") else
                    "NATIVE_SURFACE_ERROR")
            report[name]={"state":"BLOCKED","reason":reason,"stl":None,**source}
            if display_refinement and reason=="NATIVE_FACE_BUDGET" and name in ("LUL","LLL","RUL","RML","RLL"):
                from r5_integrity import preview_lobe
                try:
                    p,f,audit=preview_lobe(mask,affine,min(MAX_FACES,MAX_TOTAL_FACES-display_faces))
                    display_layers.append((name,p,f));display_faces+=len(f)
                    report[name]["display_refinement"]=audit
                except (ValueError,RuntimeError,MemoryError):
                    report[name]["display_refinement"]={"state":"BLOCKED","reason":"NO_GUARDED_DISPLAY_RECOVERY"}
    if display_refinement:
        from r6_geometry_qa import recover_lobes, sampled_surface_audit
        from r5_integrity import preview_lobe
        display_layers, recovery = recover_lobes(display_layers,masks,report,affine,MAX_TOTAL_FACES,MAX_FACES,preview_lobe)
        display_faces=sum(len(f) for _,_,f in display_layers)
        native_by_name={name:(p,f) for name,p,f in layers}
        for name,p,f in display_layers:
            if name in native_by_name:
                try:
                    report[name]["display_surface_audit"]=sampled_surface_audit(*native_by_name[name],p,f)
                    from r6_boundary import comparison
                    report[name]["triangle_comparison"]=comparison(*native_by_name[name],p,f)
                except (ValueError,RuntimeError,MemoryError):
                    report[name]["display_surface_audit"]={"state":"NOT_ASSESSED","reason":"AUDIT_ERROR"}
    else:
        recovery={"state":"DISABLED"}
    if layers:(output/"atlas.glb").write_bytes(glb(layers,transform))
    if display_layers and display_faces>MAX_TOTAL_FACES:
        display_layers=layers;display_faces=faces
        for q in report.values():
            if "display_refinement" in q:q["display_refinement"]={"state":"NATIVE_FALLBACK","reason":"TOTAL_DISPLAY_FACE_BUDGET"}
    if display_layers:
        try:(output/"atlas-display.glb").write_bytes(glb(display_layers,transform))
        except (ValueError,RuntimeError,MemoryError):
            display_layers=[];display_faces=0
            for q in report.values():
                if "display_refinement" in q:q["display_refinement"]={"state":"BLOCKED","reason":"DISPLAY_EXPORT_FAILED"}
    from r6_integrity import completeness, intersection_screen
    for name,p,f in layers:
        try:report[name]["nonincident_intersection_screen"]=intersection_screen(p,f)
        except (ValueError,RuntimeError,MemoryError):report[name]["nonincident_intersection_screen"]={"state":"NOT_ASSESSED","reason":"SCREEN_ERROR"}
    coverage=completeness(report,layers,display_layers)
    return {"layer_completeness":coverage,"display_glb":"atlas-display.glb" if display_layers else None,"state":"SURFACE_REVIEW_PENDING" if layers else "BLOCKED","layers":report,"glb":"atlas.glb" if layers else None,
            "model_from_ras_mm":transform.tolist(),"ras_from_model":np.linalg.inv(transform).tolist(),"glb_units":"m","stl_units":"mm (STL has no unit metadata)",
            "triangles":faces,"display_triangles":display_faces,"display_lobe_recovery":recovery,"display_only":True,"print_certified":False,"self_intersections_assessed":False,"clinical_navigation_allowed":False}

