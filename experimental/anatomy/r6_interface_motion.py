"""AR.11–12: native label-contact kinematics and independent map checks.
Local paired marker sensitivity is NOT a sliding-contact mechanics solution.
No change to the shared geometry, resistance, source labels, or solver.
"""
import numpy as np
from regional_twin import LOBES

PROFILE="AR11-12/1"
FACE_CAP=512
VOXEL_CAP=1024
SLIP_MODEL="DIFFERENTIAL_ISOTROPIC_TARGET_STRETCH/1"
PATCH_FRACTION=.9
MAP_TOL=2e-6
VOLUME_TOL=.02
PAIRS=[(i,j,f"{LOBES[i]}:{LOBES[j]}") for i in range(5) for j in range(i+1,5)]

def ranks(n,cap):
    return np.floor((np.arange(min(n,cap))+.5)*n/min(n,cap)).astype(np.int64) if n else np.empty(0,dtype=np.int64)

def contact_samples(labels,a):
    """Native voxel-face samples, stratified by pair and face axis."""
    groups={key:[] for _,_,key in PAIRS}
    for axis in range(3):
        lo=[slice(None)]*3;hi=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None)
        u,v=labels[tuple(lo)],labels[tuple(hi)]
        valid=(u!=v)&(u>0)&(v>0)
        idx=np.flatnonzero(valid)
        if not len(idx):continue
        uu,vv=u[valid],v[valid];codes=np.minimum(uu,vv)*6+np.maximum(uu,vv)
        tang=[k for k in range(3) if k!=axis];basis=a[:3,tang].T
        area=float(np.linalg.norm(np.cross(*basis)))
        # Coefficients of an orthogonal projection onto this native face.
        projection=basis.T@np.linalg.inv(basis@basis.T)
        for i,j,key in PAIRS:
            ids=np.flatnonzero(codes==(i+1)*6+j+1);n=len(ids)
            if not n:continue
            p=np.column_stack(np.unravel_index(idx[ids[ranks(n,FACE_CAP)]],u.shape)).astype(float);p[:,axis]+=.5
            xyz=p@a[:3,:3].T+a[:3,3]
            groups[key].append((axis,n,area,xyz,basis,projection))
    return groups

def voxel_samples(labels,a):
    """Deterministic spatial systematics; fine and nested coarse subset."""
    out={}
    counts=np.array([np.bincount(labels[:,:,k].ravel(),minlength=6)[1:6] for k in range(labels.shape[2])])
    for i,name in enumerate(LOBES):
        ends=np.cumsum(counts[:,i]);n=int(ends[-1]);ids=ranks(n,VOXEL_CAP)
        z=np.searchsorted(ends,ids,side="right");points=[]
        for k in np.unique(z):
            local=ids[z==k]-(ends[k-1] if k else 0)
            flat=np.flatnonzero(labels[:,:,k]==i+1)[local]
            xy=np.column_stack(np.unravel_index(flat,labels.shape[:2]))
            points.append(np.column_stack((xy,np.full(len(xy),k))))
        p=np.concatenate(points,axis=0)
        out[name]=(n,p@a[:3,:3].T+a[:3,3])
    return out

def jacobian(p,g,m):
    k=g["knots"];z=p[:,2]
    t=np.clip((k[-1]-z)/(k[-1]-k[0]),0,1)
    slab=np.clip(np.searchsorted(k,z,side="right")-1,0,len(k)-2)
    axial=np.where((z>=k[0])&(z<=k[-1]),1+np.asarray(m["axial_strain"])[slab],1.)
    return (1+t*m["transverse_R_amplitude"])*(1+t*m["transverse_A_amplitude"])*axial

def inverse_points(p,g,m):
    k=g["knots"];u=np.asarray(m["axial_displacement_mm"]);deformed=k+u
    if np.any(np.diff(deformed)<=0):raise ValueError("Nonmonotonic deformed knots")
    z=np.interp(p[:,2],deformed,k)
    z=np.where(p[:,2]<deformed[0],p[:,2]-u[0],np.where(p[:,2]>deformed[-1],p[:,2]-u[-1],z))
    t=np.clip((k[-1]-z)/(k[-1]-k[0]),0,1)
    scale=1+t[:,None]*np.array([m["transverse_R_amplitude"],m["transverse_A_amplitude"]])
    return np.column_stack((g["pivot"]+(p[:,:2]-g["pivot"])/scale,z))

def map_probes(g):
    k=g["knots"];z=np.r_[k[0]-1,(k[:-1]+k[1:])/2,k[-1]+1]
    xy=np.array([[-.8,-.8],[.8,-.8],[-.8,.8],[.8,.8]])*g["half"]+g["pivot"]
    return np.column_stack((np.tile(xy,(len(z),1)),np.repeat(z,4)))

def map_check(g,m,probes,samples):
    from r6_coupled_respiration import map_points
    eps=min(.001,float(np.min(np.diff(g["knots"]))) / 100.)
    numerical=np.stack([(map_points(probes+eps*d,g,m)-map_points(probes-eps*d,g,m))/(2*eps) for d in np.eye(3)],axis=2)
    det=np.linalg.det(numerical);analytic=jacobian(probes,g,m)
    interior=det[4:-4];err=float(np.max(np.abs(det-analytic)));rt=float(np.max(np.linalg.norm(inverse_points(map_points(probes,g,m),g,m)-probes,axis=1)))
    if not np.isfinite(det).all() or det.min()<=0 or err>MAP_TOL or rt>MAP_TOL or interior.min()<m["jacobian_min"]-MAP_TOL or interior.max()>m["jacobian_max"]+MAP_TOL:raise ValueError("Independent deformation verification failed")
    lobes={}
    for i,name in enumerate(LOBES):
        _,p=samples[name];j=jacobian(p,g,m)-1;fine=float(j.mean());coarse=float(j[::4].mean());published=m["achieved_voxel_center_volume_fraction"][i]
        lobes[name]={"fine_fraction":fine,"coarse_fraction":coarse,"sampling_delta_fraction":abs(fine-coarse),"published_delta_fraction":abs(fine-published)}
    return {"minimum_probe_jacobian":float(interior.min()),"maximum_probe_jacobian":float(interior.max()),"max_determinant_error":err,"max_inverse_error_mm":rt,"lobes":lobes}

def interface_check(group,g,m,centers,stretch):
    from r6_coupled_respiration import map_points
    areas=[];chords=[];weights=[];clipped=0;direction=0
    for axis,n,area,p,basis,projection in group:
        corners=[map_points(p+i*basis[0]+j*basis[1],g,m) for i,j in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]]
        a,b,c,d=corners
        mapped=(np.linalg.norm(np.cross(b-a,c-a),axis=1)+np.linalg.norm(np.cross(c-a,d-a),axis=1))/2
        # Hypothetical free isotropic expansion about each sampled lobe
        # centroid, compared tangentially on the shared native face.
        demand=stretch[0]*(p-centers[0])-stretch[1]*(p-centers[1])
        desired=demand@projection
        maximum=np.max(np.abs(desired),axis=1)
        factor=np.minimum(1.,PATCH_FRACTION/np.maximum(maximum,1e-30))
        delta=(desired*factor[:,None])@basis
        direction+=int(np.count_nonzero(maximum>1e-10))
        clipped+=int(np.count_nonzero(factor<1))
        # Paired markers remain within the SAME source face, with opposite
        # tangential offsets; both map through the same continuous geometry.
        chord=np.linalg.norm(map_points(p+delta/2,g,m)-map_points(p-delta/2,g,m),axis=1)
        areas.extend(mapped/area);chords.extend(chord);weights.extend(np.full(len(p),n*area/len(p)))
    w=np.asarray(weights);s=np.asarray(chords)
    return {"mapped_area_ratio":float(np.average(areas,weights=w)),"rms_marker_slip_mm":float(np.sqrt(np.average(s*s,weights=w))),"max_sample_marker_slip_mm":float(s.max()),"clipped_samples":clipped,"directional_samples":direction}

def derive(labels,a,g,frames,mask_sha):
    contacts=contact_samples(labels,a);samples=voxel_samples(labels,a);probes=map_probes(g)
    centers=np.array([samples[l][1].mean(axis=0) for l in LOBES])
    pairs={}
    for i,j,key in PAIRS:
        group=contacts[key];cross=i<2<=j
        pairs[key]={"state":"NO_SOURCE_CONTACT" if not group else "CROSS_LUNG_CONTACT_REVIEW" if cross else "LABEL_CONTACT_REVIEW_PENDING",
            "source_faces_by_axis":[sum(n for ax,n,*_ in group if ax==k) for k in range(3)],
            "source_area_mm2":sum(n*area for _,n,area,*_ in group),"sampled_faces":sum(len(p) for _,_,_,p,*_ in group)}
    rows=[]
    for f in frames:
        m=f["deformation"];row={"time_s":f["time_s"],"verification":map_check(g,m,probes,samples),"interfaces":{}}
        for i,j,key in PAIRS:
            # Prescribed sensitivity only (not inferred tissue traction).
            target=np.asarray(m["target_volume_fraction"])
            if np.any(target<=-1):raise ValueError("Nonpositive target volume")
            stretch=np.cbrt(1+target)-1
            row["interfaces"][key]=interface_check(contacts[key],g,m,centers[[i,j]],np.zeros(2) if i<2<=j else stretch[[i,j]]) if contacts[key] else None
        rows.append(row)
    worst=max(v[k] for row in rows for v in row["verification"]["lobes"].values() for k in ("sampling_delta_fraction","published_delta_fraction"))
    return {"profile":PROFILE,"lobes_mask_sha256":mask_sha,"geometry_only":True,"feedback_applied":False,"sliding_mechanics_solved":False,
        "slip_model":SLIP_MODEL,"native_patch_fraction":PATCH_FRACTION,"face_cap_per_pair_axis":FACE_CAP,"voxel_cap_per_lobe":VOXEL_CAP,
        "probe_count":len(probes),"sampled_lobe_centroids_ras_mm":dict(zip(LOBES,centers.tolist())),"voxel_samples":{l:{"source_voxels":n,"fine":len(p),"coarse":len(p[::4])} for l,(n,p) in samples.items()},
        "contacts":pairs,"frames":rows,"state":"SAMPLING_REVIEW_REQUIRED" if worst>VOLUME_TOL else "WITHIN_DESCRIPTIVE_TOLERANCE",
        "limitations":["Native label contacts are not verified anatomical fissures. Cross-lung contacts are flagged and receive no marker slip.",
        "Hypothetical free isotropic stretches (cube root of target volume ratio) about sampled native lobar centroids are projected tangentially. Opposite marker offsets are confined to the same source face; actual lobar geometry remains the common map. No traction, friction, contact or independently sliding tissue solve.",
        "Mapped face area uses two mapped corner triangles. Marker chord length is sampled, not geodesic slip. Map probes and nested voxel-center sample means are numerical checks, not clinical or mesh collision validation."]}

def validate_evidence(e,report):
    def finite(x):return type(x) in (float,int) and np.isfinite(x)
    def require(ok):
        if not ok:raise ValueError("Invalid interface/deformation evidence")
    def count(x):return type(x) is int and x>=0
    require(e["profile"]==PROFILE and e["lobes_mask_sha256"]==report["lobes_mask_sha256"] and e["geometry_only"] is True and e["feedback_applied"] is False and e["sliding_mechanics_solved"] is False)
    require(e["slip_model"]==SLIP_MODEL and e["native_patch_fraction"]==PATCH_FRACTION and e["face_cap_per_pair_axis"]==FACE_CAP and e["voxel_cap_per_lobe"]==VOXEL_CAP and e["probe_count"]==56)
    require(set(e["contacts"])=={key for _,_,key in PAIRS} and set(e["voxel_samples"])==set(LOBES) and set(e["sampled_lobe_centroids_ras_mm"])==set(LOBES) and all(len(v)==3 and all(finite(x) for x in v) for v in e["sampled_lobe_centroids_ras_mm"].values()))
    for l,v in e["voxel_samples"].items():
        n=report["source_geometry"]["voxel_counts"][l]
        require(v=={"source_voxels":n,"fine":min(n,VOXEL_CAP),"coarse":(min(n,VOXEL_CAP)+3)//4})
    for i,j,k in PAIRS:
        c=e["contacts"][k];n=c["source_faces_by_axis"]
        require(len(n)==3 and all(count(x) for x in n) and finite(c["source_area_mm2"]) and c["source_area_mm2"]>=0 and (sum(n)>0)==(c["source_area_mm2"]>0) and c["sampled_faces"]==sum(min(x,FACE_CAP) for x in n))
        require(c["state"]==("NO_SOURCE_CONTACT" if not sum(n) else "CROSS_LUNG_CONTACT_REVIEW" if i<2<=j else "LABEL_CONTACT_REVIEW_PENDING"))
    frames=report["last_cycle"]["frames"];require(len(e["frames"])==len(frames));worst=0.
    for row,f in zip(e["frames"],frames):
        m=f["deformation"];v=row["verification"];require(row["time_s"]==f["time_s"] and set(row["interfaces"])==set(e["contacts"]) and set(v["lobes"])==set(LOBES))
        require(all(finite(v[k]) for k in ("minimum_probe_jacobian","maximum_probe_jacobian","max_determinant_error","max_inverse_error_mm")) and 0<v["minimum_probe_jacobian"]<=v["maximum_probe_jacobian"] and v["minimum_probe_jacobian"]>=m["jacobian_min"]-MAP_TOL and v["maximum_probe_jacobian"]<=m["jacobian_max"]+MAP_TOL and 0<=v["max_determinant_error"]<=MAP_TOL and 0<=v["max_inverse_error_mm"]<=MAP_TOL)
        for i,l in enumerate(LOBES):
            x=v["lobes"][l];require(all(finite(x[k]) for k in ("fine_fraction","coarse_fraction","sampling_delta_fraction","published_delta_fraction")) and all(m["jacobian_min"]-1-MAP_TOL<=x[k]<=m["jacobian_max"]-1+MAP_TOL for k in ("fine_fraction","coarse_fraction")) and abs(x["sampling_delta_fraction"]-abs(x["fine_fraction"]-x["coarse_fraction"]))<1e-9 and abs(x["published_delta_fraction"]-abs(x["fine_fraction"]-m["achieved_voxel_center_volume_fraction"][i]))<1e-9)
            worst=max(worst,x["sampling_delta_fraction"],x["published_delta_fraction"])
        for i,j,k in PAIRS:
            q=row["interfaces"][k];c=e["contacts"][k]["sampled_faces"]
            if not c:require(q is None);continue
            require(isinstance(q,dict) and all(finite(q[x]) for x in ("mapped_area_ratio","rms_marker_slip_mm","max_sample_marker_slip_mm")) and q["mapped_area_ratio"]>0 and 0<=q["rms_marker_slip_mm"]<=q["max_sample_marker_slip_mm"]+1e-8 and all(count(q[x]) and q[x]<=c for x in ("clipped_samples","directional_samples")) and q["clipped_samples"]<=q["directional_samples"])
            if i<2<=j:require(q["max_sample_marker_slip_mm"]==0 and q["clipped_samples"]==0)
    require(e["state"]==("SAMPLING_REVIEW_REQUIRED" if worst>VOLUME_TOL else "WITHIN_DESCRIPTIVE_TOLERANCE"))
    return True
